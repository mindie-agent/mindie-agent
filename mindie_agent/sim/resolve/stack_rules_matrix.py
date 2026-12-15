# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite declarative capability matrices across all 9 architectural families and diffusion.

[Role] Hold the immutable trait -> implementation, quantization, communication,
  and structural-family capability tables shared by ``stack_rules.py`` and
  ``stack_solvers.py``, keeping every rule traceable to an open-source
  ``source_ref``.
[Invariants] Strictly finite frozen dataclasses and tuples: zero DSL, zero
  dynamic expressions, zero callbacks, zero priority override chains, and zero
  model-name branching (AG014).
[Timeouts & Locks] Pure frozen constants; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

StackTrackId = Literal["rc1", "nightly"]
ArchFamilyId = Literal["A2", "A3", "A5"]
StackDomainId = Literal["llm", "vlm", "diffusion"]
TraitKind = Literal[
    "attention",
    "ffn",
    "cache",
    "speculation",
    "overlap",
    "capture",
    "norm",
    "hyper_conn",
    "engram",
    "comm",
    "quant",
    "diffusion",
]
ConstraintKind = Literal[
    "arch_quant",
    "mc2_hardware",
    "mc2_shared_gate",
    "mc2_hierarchy_mutex",
    "mso_mc2_mutex",
    "block_size_alignment",
    "pcp_dcp_compat",
    "synthetic_draft",
    "sparse_kv_offload",
    "force_eplb",
    "expert_offload",
    "mix_placement",
    "sp_qar_mutex",
    "stack_arch",
    "stack_capture",
    "diffusion_domain",
]
ConstraintSeverity = Literal["reject", "downgrade"]
RuleMinTrack = Literal["any", "nightly"]

_ALL_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A2", "A3", "A5"})
_A2_A3_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A2", "A3"})
_A3_A5_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A3", "A5"})
_A5_ONLY_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A5"})

_SRC_ATTN_V1: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/attention/attention_v1.py"
_SRC_MLA_V1: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/attention/mla_v1.py"
_SRC_SFA_V1: Final[str] = "vllm-ascend@main:vllm_ascend/attention/sfa_v1.py"
_SRC_ACL_GRAPH: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/compilation/acl_graph.py"
_SRC_ACTIVATION: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/ops/activation.py"
_SRC_NORM: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/ops/layernorm.py"
_SRC_FLA_CHUNK: Final[str] = "vllm-ascend@main:vllm_ascend/ops/fla/chunk.py"
_SRC_FLA_KDA: Final[str] = "vllm-ascend@main:vllm_ascend/ops/fla/kda.py"
_SRC_MOE_COMM: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/ops/fused_moe/moe_comm_method.py"
_SRC_MOE_DISP: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/ops/fused_moe/token_dispatcher.py"
_SRC_MOE_DISP_MAIN: Final[str] = "vllm-ascend@main:vllm_ascend/ops/fused_moe/token_dispatcher.py"
_SRC_FUSED_MOE: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/ops/fused_moe/fused_moe.py"
_SRC_FORCE_EPLB: Final[str] = "vllm-ascend@main:vllm_ascend/ops/fused_moe/force_eplb.py"
_SRC_MTP: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/spec_decode/mtp_proposer.py"
_SRC_MTP_MAIN: Final[str] = "vllm-ascend@main:vllm_ascend/spec_decode/mtp_proposer.py"
_SRC_EAGLE: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/spec_decode/eagle_proposer.py"
_SRC_NGRAM: Final[str] = "vllm@v0.19.0:vllm/v1/spec_decode/ngram_proposer.py"
_SRC_QUANT_RC1: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/quantization/quant_config.py"
_SRC_QUANT_MAIN: Final[str] = "vllm-ascend@main:vllm_ascend/quantization/quant_config.py"
_SRC_PAR_STATE: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/distributed/parallel_state.py"
_SRC_CP_MAIN: Final[str] = "vllm-ascend@main:vllm_ascend/attention/context_parallel/common_cp.py"
_SRC_HC_TRITON: Final[str] = "vllm-ascend@main:vllm_ascend/ops/triton/hyper_connections.py"
_SRC_PLE_TRITON: Final[str] = "vllm-ascend@main:vllm_ascend/ops/triton/ple_engram.py"
_SRC_TORCH_NPU_GRAPH: Final[str] = "torch_npu@main:torch_npu/npu/graphs.py"
_SRC_MINDIE_SD_ATTN: Final[str] = "mindie-sd@main:mindiesd/layers/attention/sparse_attention.py"
_SRC_MINDIE_SD_NORM: Final[str] = "mindie-sd@main:mindiesd/layers/norm.py"
_SRC_MINDIE_SD_SP: Final[str] = "mindie-sd@main:mindiesd/layers/attention/sequence_parallel.py"


@dataclass(frozen=True, slots=True)
class TraitImplementationRule:
    """Declarative structural trait -> kernel/mechanism implementation rule."""

    rule_id: str
    trait_kind: TraitKind
    trait_value: str
    arch_families: frozenset[ArchFamilyId]
    required_providers: frozenset[str]
    implementation_id: str
    aclnn_symbol: str
    source_ref: str
    min_track: RuleMinTrack = "any"


@dataclass(frozen=True, slots=True)
class QuantCapabilityRule:
    """Declarative quantization method compatibility and storage rule."""

    quant_method: str
    arch_families: frozenset[ArchFamilyId]
    weight_bytes_per_elem: float
    requires_a5_isa: bool
    supports_kv_cache: bool
    supports_indexer_cache: bool
    supports_megamoe: bool
    prefers_weight_nz_on_a2_a3: bool
    source_ref: str


@dataclass(frozen=True, slots=True)
class CommCapabilityRule:
    """Declarative distributed communication protocol capability rule."""

    comm_id: str
    comm_kind: str
    arch_families: frozenset[ArchFamilyId]
    min_track: RuleMinTrack
    requires_ep_gt_1: bool
    allows_pp_gt_1: bool
    aclnn_symbol: str
    source_ref: str


@dataclass(frozen=True, slots=True)
class StructuralFamilyCapabilityRule:
    """Declarative capability envelope keyed strictly by orthogonal structural traits."""

    family_key: str
    attention_traits: tuple[str, ...]
    ffn_traits: tuple[str, ...]
    cache_allocator: str
    supported_archs: frozenset[ArchFamilyId]
    supports_pcp: bool
    supports_dcp: bool
    supports_recover_ssm: bool
    supports_sparse_kv_offload: bool
    supports_force_eplb: bool
    supports_mlapo: bool
    source_ref: str


TRAIT_IMPLEMENTATION_RULES: Final[tuple[TraitImplementationRule, ...]] = (
    # 1. Dense GQA & Standard Paged KV + Capture
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_GQA_PAGED",
        trait_kind="attention",
        trait_value="gqa",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="paged_attention_gqa",
        aclnn_symbol="aclnnPagedAttention",
        source_ref=_SRC_ATTN_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_GQA_SLIDING_WINDOW",
        trait_kind="attention",
        trait_value="gqa_sliding_window",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="sliding_window_paged_gqa",
        aclnn_symbol="aclnnFusedInferAttentionScore",
        source_ref=_SRC_ATTN_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_GQA_BLOCKMAX_INDEXER",
        trait_kind="attention",
        trait_value="gqa_blockmax",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_dsa"}),
        implementation_id="blockmax_indexed_gqa",
        aclnn_symbol="aclnnFusedInferAttentionScore",
        source_ref=_SRC_SFA_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_GQA_REGION_CSA",
        trait_kind="attention",
        trait_value="gqa_region_csa",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_dsa"}),
        implementation_id="region_csa_indexed_gqa",
        aclnn_symbol="aclnnFusedInferAttentionScore",
        source_ref=_SRC_SFA_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_GQA_QSA_FULL",
        trait_kind="attention",
        trait_value="gqa_qsa_full",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_dsa"}),
        implementation_id="qsa_full_indexed_gqa",
        aclnn_symbol="aclnnSparseFlashAttention",
        source_ref=_SRC_SFA_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_DENSE_TP",
        trait_kind="ffn",
        trait_value="dense",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="dense_swiglu_tp",
        aclnn_symbol="aclnnSwiGlu",
        source_ref=_SRC_ACTIVATION,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_DENSE_GEGLU",
        trait_kind="ffn",
        trait_value="dense_geglu",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="dense_geglu_tp",
        aclnn_symbol="aclnnGeGlu",
        source_ref=_SRC_ACTIVATION,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CAPTURE_ACLGRAPH_FULL_DECODE",
        trait_kind="capture",
        trait_value="full_decode_only",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="aclgraph_full_decode",
        aclnn_symbol="aclmdlRICaptureBegin",
        source_ref=_SRC_ACL_GRAPH,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CAPTURE_ACLGRAPH_FULL",
        trait_kind="capture",
        trait_value="full",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="aclgraph_full",
        aclnn_symbol="aclmdlRICaptureBegin",
        source_ref=_SRC_ACL_GRAPH,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CAPTURE_ACLGRAPH_PIECEWISE",
        trait_kind="capture",
        trait_value="piecewise",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="aclgraph_piecewise",
        aclnn_symbol="aclmdlRICaptureBegin",
        source_ref=_SRC_ACL_GRAPH,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CAPTURE_ACLGRAPH_FULL_AND_PIECEWISE",
        trait_kind="capture",
        trait_value="full_and_piecewise",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="aclgraph_full_and_piecewise",
        aclnn_symbol="aclmdlRICaptureBegin",
        source_ref=_SRC_ACL_GRAPH,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CAPTURE_EAGER",
        trait_kind="capture",
        trait_value="eager",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="raw_eager_dispatch",
        aclnn_symbol="aclrtLaunchKernel",
        source_ref=_SRC_TORCH_NPU_GRAPH,
    ),
    # 2. MLA + DSA + Compressed CSA2 + MLAPO + Paged KV / Shared KV / Paired SFA
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_MLA_ABSORBED",
        trait_kind="attention",
        trait_value="mla",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset({"cann_ops_mla"}),
        implementation_id="absorbed_paged_mla",
        aclnn_symbol="aclnnMultiHeadLatentAttention",
        source_ref=_SRC_MLA_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_MLA_DSA_SPARSE",
        trait_kind="attention",
        trait_value="mla_dsa",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_dsa"}),
        implementation_id="sparse_flash_mla_dsa",
        aclnn_symbol="aclnnSparseFlashAttention",
        source_ref=_SRC_SFA_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_MLA_CSA2_COMPRESSED",
        trait_kind="attention",
        trait_value="mla_csa2_c4",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_dsa"}),
        implementation_id="compressed_csa2_sparse_mla",
        aclnn_symbol="aclnnSparseFlashAttention",
        source_ref=_SRC_SFA_V1,
        min_track="nightly",
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_MLAPO_PROLOG",
        trait_kind="attention",
        trait_value="mlapo",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_mlapo"}),
        implementation_id="mlapo_fused_prolog",
        aclnn_symbol="aclnnMlaPrologV3WeightNz",
        source_ref=_SRC_MLA_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CACHE_PAGED_KV",
        trait_kind="cache",
        trait_value="paged_kv",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="paged_kv_block_pool",
        aclnn_symbol="aclnnScatterPaKvCache",
        source_ref=_SRC_ATTN_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CACHE_SHARED_KV_OWNER",
        trait_kind="cache",
        trait_value="shared_kv_owner",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="shared_kv_cross_layer_pool",
        aclnn_symbol="aclnnScatterPaKvCache",
        source_ref=_SRC_ATTN_V1,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_CACHE_PAIRED_SFA",
        trait_kind="cache",
        trait_value="paired_sfa",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_dsa"}),
        implementation_id="paired_sfa_dual_block_pool",
        aclnn_symbol="aclnnSparseFlashAttention",
        source_ref=_SRC_SFA_V1,
    ),
    # 3. Recurrent Linear Attention (GDN / KDA) + MoE Comm + Overlap + Speculation
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_GDN_RECURRENT",
        trait_kind="attention",
        trait_value="gdn",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_gdn"}),
        implementation_id="gdn_gated_delta_net",
        aclnn_symbol="aclnnGatedDeltaRule",
        source_ref=_SRC_FLA_CHUNK,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ATTN_KDA_RECURRENT",
        trait_kind="attention",
        trait_value="kda",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"fla_npu"}),
        implementation_id="kda_kernel_delta_attention",
        aclnn_symbol="aclnnKdaRecurrent",
        source_ref=_SRC_FLA_KDA,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_MOE_ALLTOALL",
        trait_kind="ffn",
        trait_value="moe_alltoall",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="moe_alltoall_grouped_matmul",
        aclnn_symbol="aclnnGroupedMatmulV4",
        source_ref=_SRC_MOE_COMM,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_MOE_ALLGATHER",
        trait_kind="ffn",
        trait_value="moe_allgather",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="moe_allgather_grouped_matmul",
        aclnn_symbol="aclnnGroupedMatmulV4",
        source_ref=_SRC_MOE_COMM,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_MOE_MC2",
        trait_kind="ffn",
        trait_value="moe_mc2",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="moe_fused_mc2",
        aclnn_symbol="aclnnMoeDistributeDispatchV2",
        source_ref=_SRC_MOE_DISP,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_MOE_MEGAMOE",
        trait_kind="ffn",
        trait_value="moe_megamoe",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset({"cann_ops_megamoe"}),
        implementation_id="moe_megamoe_fused",
        aclnn_symbol="aclnnMegaMoeDispatchFfnCombine",
        source_ref=_SRC_MOE_DISP_MAIN,
        min_track="nightly",
    ),
    TraitImplementationRule(
        rule_id="TRAIT_FFN_MOE_GMM_SWIGLU_QUANT",
        trait_kind="ffn",
        trait_value="gmm_swiglu_quant",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="grouped_matmul_swiglu_quant",
        aclnn_symbol="aclnnGroupedMatmulSwigluQuant",
        source_ref=_SRC_FUSED_MOE,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_OVERLAP_MSO_SHARED_EXPERT",
        trait_kind="overlap",
        trait_value="mso_shared_expert",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="multistream_shared_expert_overlap",
        aclnn_symbol="aclrtStreamWaitEvent",
        source_ref=_SRC_FUSED_MOE,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_SPEC_MTP_VERIFY",
        trait_kind="speculation",
        trait_value="mtp",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="mtp_speculative_verify",
        aclnn_symbol="aclnnMtpVerify",
        source_ref=_SRC_MTP,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_SPEC_MTP_RECOVER_SSM",
        trait_kind="speculation",
        trait_value="mtp_recover_ssm",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="mtp_recover_ssm_rollback",
        aclnn_symbol="aclnnRecoverSsmState",
        source_ref=_SRC_MTP_MAIN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_SPEC_EAGLE_VERIFY",
        trait_kind="speculation",
        trait_value="eagle3",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="eagle3_speculative_verify",
        aclnn_symbol="aclnnPagedAttention",
        source_ref=_SRC_EAGLE,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_SPEC_DFLASH_BLOCK_VERIFY",
        trait_kind="speculation",
        trait_value="dflash",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="dflash_block_speculative_verify",
        aclnn_symbol="aclnnPagedAttention",
        source_ref=_SRC_MTP_MAIN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_SPEC_DSPARK_BLOCK_VERIFY",
        trait_kind="speculation",
        trait_value="dspark",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="dspark_block_speculative_verify",
        aclnn_symbol="aclnnPagedAttention",
        source_ref=_SRC_MTP_MAIN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_SPEC_NGRAM_LOOKUP",
        trait_kind="speculation",
        trait_value="ngram",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="ngram_host_proposer_verify",
        aclnn_symbol="aclnnPagedAttention",
        source_ref=_SRC_NGRAM,
    ),
    # 4. Norms, Hyper-Connections, PLE / Engram
    TraitImplementationRule(
        rule_id="TRAIT_NORM_RMSNORM",
        trait_kind="norm",
        trait_value="rmsnorm",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="add_rmsnorm_standard",
        aclnn_symbol="aclnnAddRmsNorm",
        source_ref=_SRC_NORM,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_NORM_UNIT_OFFSET_RMSNORM",
        trait_kind="norm",
        trait_value="unit_offset_rmsnorm",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="unit_offset_rmsnorm",
        aclnn_symbol="aclnnRmsNorm",
        source_ref=_SRC_NORM,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_HC_SINKHORN",
        trait_kind="hyper_conn",
        trait_value="mhc_sinkhorn",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="mhc_sinkhorn_residual_mix",
        aclnn_symbol="aclnnMatmul",
        source_ref=_SRC_HC_TRITON,
        min_track="nightly",
    ),
    TraitImplementationRule(
        rule_id="TRAIT_HC_LOWRANK",
        trait_kind="hyper_conn",
        trait_value="lowrank_hc",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="lowrank_gated_hc",
        aclnn_symbol="aclnnMatmul",
        source_ref=_SRC_HC_TRITON,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ENGRAM_PLE_NGRAM_CONV",
        trait_kind="engram",
        trait_value="ple_ngram_conv",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="ple_per_layer_ngram_conv",
        aclnn_symbol="aclnnCausalConv1d",
        source_ref=_SRC_PLE_TRITON,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_ENGRAM_HOST_OFFLOAD",
        trait_kind="engram",
        trait_value="shared_engram_offload",
        arch_families=_A3_A5_ARCHS,
        required_providers=frozenset(),
        implementation_id="shared_engram_host_lookup",
        aclnn_symbol="aclnnEmbedding",
        source_ref=_SRC_PLE_TRITON,
    ),
    # 5. Diffusion / DiT Domain Traits (Zero LLM KV Cache)
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_DIT_DENOISE",
        trait_kind="diffusion",
        trait_value="dit_denoise",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="stateless_dit_denoise_block",
        aclnn_symbol="aclnnFlashAttentionScore",
        source_ref=_SRC_MINDIE_SD_ATTN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_ADALAYERNORM",
        trait_kind="diffusion",
        trait_value="dit_adalayernorm",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset({"mindie_sd_ops"}),
        implementation_id="mindie_sd_adalayernorm",
        aclnn_symbol="aclnnAdaLayerNorm",
        source_ref=_SRC_MINDIE_SD_NORM,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_NORM_ROPE_CONCAT",
        trait_kind="diffusion",
        trait_value="dit_norm_rope_concat",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset({"mindie_sd_ops"}),
        implementation_id="mindie_sd_norm_rope_concat",
        aclnn_symbol="aclnnRotaryPositionEmbedding",
        source_ref=_SRC_MINDIE_SD_NORM,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_SPARSE_RAINFUSION",
        trait_kind="diffusion",
        trait_value="dit_sparse_rainfusion",
        arch_families=_A2_A3_ARCHS,
        required_providers=frozenset({"mindie_sd_ops"}),
        implementation_id="mindie_sd_rainfusion",
        aclnn_symbol="aclnnBlockSparseAttention",
        source_ref=_SRC_MINDIE_SD_ATTN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_SPARSE_ADA_BSA",
        trait_kind="diffusion",
        trait_value="dit_sparse_ada_bsa",
        arch_families=_A2_A3_ARCHS,
        required_providers=frozenset({"mindie_sd_ops"}),
        implementation_id="mindie_sd_ada_bsa",
        aclnn_symbol="aclnnBlockSparseAttention",
        source_ref=_SRC_MINDIE_SD_ATTN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_SPARSE_EAGLE_BSA",
        trait_kind="diffusion",
        trait_value="dit_sparse_eagle_bsa",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset({"mindie_sd_ops"}),
        implementation_id="mindie_sd_eagle_bsa",
        aclnn_symbol="aclnnBlockSparseAttention",
        source_ref=_SRC_MINDIE_SD_ATTN,
    ),
    TraitImplementationRule(
        rule_id="TRAIT_DIFFUSION_ULYSSES_SP",
        trait_kind="diffusion",
        trait_value="dit_ulysses_sp",
        arch_families=_ALL_ARCHS,
        required_providers=frozenset(),
        implementation_id="dit_ulysses_alltoall_sp",
        aclnn_symbol="HcclAlltoAll",
        source_ref=_SRC_MINDIE_SD_SP,
    ),
)

QUANT_CAPABILITY_RULES: Final[tuple[QuantCapabilityRule, ...]] = (
    QuantCapabilityRule("none", _ALL_ARCHS, 2.0, False, True, True, True, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("auto", _ALL_ARCHS, 2.0, False, True, True, True, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("fp32", _ALL_ARCHS, 4.0, False, True, True, False, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("float32", _ALL_ARCHS, 4.0, False, True, True, False, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("bf16", _ALL_ARCHS, 2.0, False, True, True, True, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("bfloat16", _ALL_ARCHS, 2.0, False, True, True, True, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("fp16", _ALL_ARCHS, 2.0, False, True, True, True, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("float16", _ALL_ARCHS, 2.0, False, True, True, True, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("int8", _ALL_ARCHS, 1.0, False, True, True, True, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("c8", _ALL_ARCHS, 1.0, False, True, True, False, False, _SRC_QUANT_RC1),
    QuantCapabilityRule("w8a8", _ALL_ARCHS, 1.0, False, False, False, True, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("w8a8_dynamic", _ALL_ARCHS, 1.0, False, False, False, True, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("w8a8_static", _ALL_ARCHS, 1.0, False, False, False, True, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("w8a16", _ALL_ARCHS, 1.0, False, False, False, False, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("w4a8", _ALL_ARCHS, 0.5, False, False, False, True, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("w4a8_dynamic", _ALL_ARCHS, 0.5, False, False, False, True, True, _SRC_QUANT_MAIN),
    QuantCapabilityRule("w4a16", _ALL_ARCHS, 0.5, False, False, False, False, True, _SRC_QUANT_RC1),
    QuantCapabilityRule("w4a4", _A3_A5_ARCHS, 0.5, False, False, False, False, True, _SRC_QUANT_MAIN),
    QuantCapabilityRule("int4", _A3_A5_ARCHS, 0.5, False, False, False, False, True, _SRC_QUANT_MAIN),
    QuantCapabilityRule("fp8", _A5_ONLY_ARCHS, 1.0, True, True, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("fp8_e4m3", _A5_ONLY_ARCHS, 1.0, True, True, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("fp8_e4m3fn", _A5_ONLY_ARCHS, 1.0, True, True, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("fp8_e5m2", _A5_ONLY_ARCHS, 1.0, True, True, False, False, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("hifp8", _A5_ONLY_ARCHS, 1.0, True, True, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("hifloat8", _A5_ONLY_ARCHS, 1.0, True, True, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("mxfp8", _A5_ONLY_ARCHS, 1.0, True, True, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("mxfp4", _A5_ONLY_ARCHS, 0.5, True, False, True, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("fp4", _A5_ONLY_ARCHS, 0.5, True, False, False, True, False, _SRC_QUANT_MAIN),
    QuantCapabilityRule("turboquant_4bit_nc", _A3_A5_ARCHS, 0.5, False, True, False, False, False, _SRC_QUANT_MAIN),
)

COMM_CAPABILITY_RULES: Final[tuple[CommCapabilityRule, ...]] = (
    CommCapabilityRule("COMM_TP_ALLREDUCE", "tp_allreduce", _ALL_ARCHS, "any", False, True, "HcclAllReduce", _SRC_PAR_STATE),
    CommCapabilityRule("COMM_SP_FLASHCOMM1", "sp_flashcomm1", _ALL_ARCHS, "any", False, False, "HcclReduceScatter", _SRC_PAR_STATE),
    CommCapabilityRule("COMM_EP_ALLTOALL", "moe_alltoall", _ALL_ARCHS, "any", True, True, "HcclAlltoAllV", _SRC_MOE_COMM),
    CommCapabilityRule("COMM_EP_ALLGATHER", "moe_allgather", _ALL_ARCHS, "any", True, True, "HcclAllGather", _SRC_MOE_COMM),
    CommCapabilityRule("COMM_MC2_DISPATCH_COMBINE", "mc2", _A3_A5_ARCHS, "any", True, True, "aclnnMoeDistributeDispatchV2", _SRC_MOE_DISP),
    CommCapabilityRule("COMM_MC2_MEGAMOE", "megamoe", _A3_A5_ARCHS, "any", True, True, "aclnnMegaMoeDispatchFfnCombine", _SRC_MOE_DISP_MAIN),
    CommCapabilityRule("COMM_MC2_MEGAMOE_SHARED", "megamoe_shared", _A5_ONLY_ARCHS, "nightly", True, True, "aclnnMegaMoeDispatchFfnCombine", _SRC_MOE_DISP_MAIN),
    CommCapabilityRule("COMM_FORCE_EPLB_DP_EP", "force_eplb_dp_ep", _ALL_ARCHS, "any", True, True, "aclnnMoeDistributeDispatchV2", _SRC_FORCE_EPLB),
    CommCapabilityRule("COMM_FORCE_EPLB_MC2_TP", "force_eplb_mc2_tp", _A5_ONLY_ARCHS, "any", True, True, "aclnnMoeDistributeDispatchV3", _SRC_FORCE_EPLB),
    CommCapabilityRule("COMM_FORCE_EPLB_SP_MC2", "force_eplb_sp_mc2", _A5_ONLY_ARCHS, "any", True, True, "aclnnMoeDistributeDispatchV3", _SRC_FORCE_EPLB),
    CommCapabilityRule("COMM_PP_P2P", "pp_send_recv", _ALL_ARCHS, "any", False, True, "HcclSend", _SRC_PAR_STATE),
    CommCapabilityRule("COMM_PCP_KV_GATHER", "pcp_kv_gather", _A3_A5_ARCHS, "any", False, True, "HcclAllGather", _SRC_CP_MAIN),
    CommCapabilityRule("COMM_DCP_Q_ALLTOALL", "dcp_q_alltoall", _A3_A5_ARCHS, "any", False, True, "HcclAlltoAll", _SRC_CP_MAIN),
    CommCapabilityRule("COMM_DIT_ULYSSES_SP", "dit_ulysses_sp", _ALL_ARCHS, "any", False, False, "HcclAlltoAll", _SRC_MINDIE_SD_SP),
)

# Finite structural-family matrix covering all 9 LLM architecture families + diffusion
# keyed strictly by orthogonal structural traits (zero model names — AG014-clean).
STRUCTURAL_FAMILY_CAPABILITY_RULES: Final[tuple[StructuralFamilyCapabilityRule, ...]] = (
    StructuralFamilyCapabilityRule(
        family_key="gqa_dense",
        attention_traits=("gqa",),
        ffn_traits=("dense",),
        cache_allocator="standard",
        supported_archs=_ALL_ARCHS,
        supports_pcp=True,
        supports_dcp=False,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=False,
        supports_force_eplb=False,
        supports_mlapo=False,
        source_ref=_SRC_ATTN_V1,
    ),
    StructuralFamilyCapabilityRule(
        family_key="gqa_blockmax_moe",
        attention_traits=("gqa", "gqa_blockmax"),
        ffn_traits=("moe_alltoall", "moe_mc2", "moe_megamoe"),
        cache_allocator="standard",
        supported_archs=_ALL_ARCHS,
        supports_pcp=True,
        supports_dcp=True,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=False,
        supports_force_eplb=True,
        supports_mlapo=False,
        source_ref=_SRC_SFA_V1,
    ),
    StructuralFamilyCapabilityRule(
        family_key="gqa_sliding_shared_kv",
        attention_traits=("gqa", "gqa_sliding_window"),
        ffn_traits=("dense_geglu", "moe_alltoall"),
        cache_allocator="standard",
        supported_archs=_ALL_ARCHS,
        supports_pcp=True,
        supports_dcp=False,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=False,
        supports_force_eplb=True,
        supports_mlapo=False,
        source_ref=_SRC_ATTN_V1,
    ),
    StructuralFamilyCapabilityRule(
        family_key="mla_compressed_csa2",
        attention_traits=("mla", "mla_csa2_c4"),
        ffn_traits=("moe_alltoall", "moe_mc2", "moe_megamoe"),
        cache_allocator="standard",
        supported_archs=_A3_A5_ARCHS,
        supports_pcp=True,
        supports_dcp=True,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=False,
        supports_force_eplb=True,
        supports_mlapo=True,
        source_ref=_SRC_SFA_V1,
    ),
    StructuralFamilyCapabilityRule(
        family_key="gqa_region_csa",
        attention_traits=("gqa", "gqa_region_csa"),
        ffn_traits=("dense", "moe_alltoall", "moe_mc2"),
        cache_allocator="standard",
        supported_archs=_A3_A5_ARCHS,
        supports_pcp=True,
        supports_dcp=True,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=False,
        supports_force_eplb=True,
        supports_mlapo=False,
        source_ref=_SRC_SFA_V1,
    ),
    StructuralFamilyCapabilityRule(
        family_key="gdn_gqa_hybrid",
        attention_traits=("gdn", "gqa"),
        ffn_traits=("dense", "moe_alltoall", "moe_mc2", "moe_megamoe"),
        cache_allocator="standard",
        supported_archs=_A3_A5_ARCHS,
        supports_pcp=False,
        supports_dcp=False,
        supports_recover_ssm=True,
        supports_sparse_kv_offload=False,
        supports_force_eplb=True,
        supports_mlapo=False,
        source_ref=_SRC_FLA_CHUNK,
    ),
    StructuralFamilyCapabilityRule(
        family_key="gdn_qsa_ple_hc",
        attention_traits=("gdn", "gqa_qsa_full"),
        ffn_traits=("moe_alltoall", "moe_mc2", "moe_megamoe"),
        cache_allocator="standard",
        supported_archs=_A3_A5_ARCHS,
        supports_pcp=True,
        supports_dcp=True,
        supports_recover_ssm=True,
        supports_sparse_kv_offload=False,
        supports_force_eplb=True,
        supports_mlapo=False,
        source_ref=_SRC_PLE_TRITON,
    ),
    StructuralFamilyCapabilityRule(
        family_key="mla_dsa",
        attention_traits=("mla", "mla_dsa"),
        ffn_traits=("dense", "moe_alltoall", "moe_mc2", "moe_megamoe"),
        cache_allocator="standard",
        supported_archs=_A3_A5_ARCHS,
        supports_pcp=True,
        supports_dcp=True,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=True,
        supports_force_eplb=True,
        supports_mlapo=True,
        source_ref=_SRC_SFA_V1,
    ),
    StructuralFamilyCapabilityRule(
        family_key="kda_mla",
        attention_traits=("kda", "mla", "mla_dsa"),
        ffn_traits=("dense", "moe_alltoall", "moe_mc2", "moe_megamoe"),
        cache_allocator="paired_sfa",
        supported_archs=_A3_A5_ARCHS,
        supports_pcp=True,
        supports_dcp=True,
        supports_recover_ssm=True,
        supports_sparse_kv_offload=True,
        supports_force_eplb=True,
        supports_mlapo=True,
        source_ref=_SRC_FLA_KDA,
    ),
    StructuralFamilyCapabilityRule(
        family_key="diffusion_dit",
        attention_traits=("dit_denoise",),
        ffn_traits=("dense",),
        cache_allocator="none",
        supported_archs=_ALL_ARCHS,
        supports_pcp=False,
        supports_dcp=False,
        supports_recover_ssm=False,
        supports_sparse_kv_offload=False,
        supports_force_eplb=False,
        supports_mlapo=False,
        source_ref=_SRC_MINDIE_SD_ATTN,
    ),
)

__all__ = [
    "COMM_CAPABILITY_RULES",
    "QUANT_CAPABILITY_RULES",
    "STRUCTURAL_FAMILY_CAPABILITY_RULES",
    "TRAIT_IMPLEMENTATION_RULES",
    "ArchFamilyId",
    "CommCapabilityRule",
    "ConstraintKind",
    "ConstraintSeverity",
    "QuantCapabilityRule",
    "RuleMinTrack",
    "StackDomainId",
    "StackTrackId",
    "StructuralFamilyCapabilityRule",
    "TraitImplementationRule",
    "TraitKind",
]
