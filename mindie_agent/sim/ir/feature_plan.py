# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen feature configuration and execution evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, get_args

from mindie_agent.contracts.ir.types import KvTransferProtocol, MeshAxisName, Phase
from mindie_agent.sim.ir.bindings import CanonicalBytesEncoder, CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import (
    AxisName,
    KernelId,
    LayerGroupId,
    ModelingError,
    OccurrenceKey,
    RegionId,
    SortedLabels,
    cached_canonical_sha256,
    is_format_token,
)
from .cache_abi import StateEffect
from .comm_group_algebra import force_eplb_communicator_eligible
from .leaf_linkage import SpeculativeMethod
from .linear_sharding import (
    PerLinearShardingPolicy,
    QuantFormatSpec,
    QuantTransformOp,
    StorageLayoutKind,
)
from .memory_ledger import OffloadPolicySpec
from .total_values import Slot

FeatureStateKind = Literal["enabled", "disabled", "rejected", "not_applicable"]
FeatureSourceLayer = Literal[
    "explicit_caller",
    "exclude_optimizations",
    "stack_policy",
    "hardware_abi_gate",
    "mutual_exclusion",
    "stack_default",
]
StackBindingMaturity = Literal["merged", "unmerged_pr", "target_ideal", "runtime_knob"]
FeatureTrack = Literal["eager", "shipping", "proposed", "target"]
DeploymentRole = Literal["colocated", "pd_disaggregated", "pd_prefill", "pd_decode"]
StepPhase = Literal["prefill", "decode", "mixed", "denoise", "text_encode", "vae_decode", "vision_encode"]
MhcBoundaryMode = Literal["none", "pr", "ideal"]
EplbMode = Literal["off", "dynamic", "static"]
ForceEplbMode = Literal["off", "sp_mc2", "mc2_tp", "dp_ep"]
ForceEplbTransportKind = Literal["", "alltoall", "mc2", "allgather"]
MoeCommPolicy = Literal["auto", "allgather", "alltoall", "alltoallv", "mc2", "dynamic", "ep_alltoall"]
QuantAllReduceDtype = Literal["none", "int8", "mxfp8"]
MambaCacheMode = Literal["none", "align"]
MambaCacheDtype = Literal["auto", "bf16", "fp16", "fp32"]
ArchFamilyCode = Literal["", "A2", "A3", "A5"]
CapturedExecutionMode = Literal["", "NONE", "PIECEWISE", "FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE"]
BindingOriginKind = Literal["caller", "stack_profile", "body_default"]
KdaParallelAxisKind = Literal["", "head", "sequence", "cp", "tp", "tp_x_pcp"]
ModelCoverageKind = Literal["unknown", "complete", "partial"]
ModelDomainKind = Literal["", "llm", "vlm", "diffusion", "multimodal"]
CacheAllocatorKind = Literal[
    "",
    "standard",
    "paired_sfa",
    "component",
    "shared_slab",
    "shared_slab_private_aux",
]
RuntimeKvPoolStorageKind = Literal["", "paged", "flat_slab"]
RuntimeMambaCacheMode = Literal["", "none", "align"]
RuntimeMambaCacheDtype = Literal["", "auto", "bf16", "fp16", "fp32"]
MmEncoderTpMode = Literal["", "weights", "data"]
SpScopeKind = Literal["", "all", "body", "draft", "moe_only", "attention_only"]
RuntimeOptimizationMode = Literal["", "simulation", "modeling"]
StageEAdmissionModeKind = Literal[
    "",
    "certified_shipping",
    "uncertified_structural_probe",
    "DIAGNOSTIC_UNSEALED",
]
StageEProvenanceTierKind = Literal[
    "",
    "SEALED_SIMULATION",
    "UNCERTIFIED_STRUCTURAL_PROBE",
    "LEGACY_A2_ARCHIVED",
    "THEORETICAL_UPPER_BOUND",
    "DIAGNOSTIC_UNSEALED",
]
DcpOutputMergeKind = Literal["", "alltoall", "allgather", "local"]
_MAMBA_CACHE_MEMBERS: tuple[MambaCacheDtype, ...] = get_args(MambaCacheDtype)
_MAMBA_CACHE_DTYPES: frozenset[str] = frozenset(_MAMBA_CACHE_MEMBERS)
_MAMBA_CACHE_DTYPE_ALIASES: Mapping[str, MambaCacheDtype] = MappingProxyType({
    "": "auto",
    "auto": "auto",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
})


def parse_mamba_cache_dtype(raw: str) -> MambaCacheDtype:
    """Parse a Mamba/GDN recurrent cache dtype option into ``MambaCacheDtype``."""
    if not isinstance(raw, str):
        raise ModelingError(f"invalid_mamba_cache_dtype:{raw!r}")
    token = raw.strip().lower()
    if token not in _MAMBA_CACHE_DTYPE_ALIASES:
        raise ModelingError(f"invalid_mamba_cache_dtype:{raw}")
    return _MAMBA_CACHE_DTYPE_ALIASES[token]
KvPoolStorageLayout = Literal["paged", "flat_slab"]
SpeculativeDraftMode = Literal[
    "",
    "none",
    "mtp",
    "eagle",
    "eagle3",
    "dflash",
    "dflash2",
    "dspark",
    "ngram",
    "ngram_gpu",
    "draft_model",
    "verify",
    "draft_verify",
    "custom",
]
ConnectorKind = Literal[
    "none",
    "kv_handoff_v1",
    "kv_handoff_v2",
    "kv_handoff_push",
    "kv_handoff_hybrid",
    "kv_handoff_d2rh",
    "ascend_store",
    "hisparse",
    "preempt_offload",
    "npu_offload",
]
_LegacyPassId = Literal[
    "norm_quant",
    "residual_norm",
    "unit_offset_rmsnorm",
    "fp32_residual_norm",
    "qkv_norm_rope",
    "mla_prolog_v3",
    "mhc_boundary_pr",
    "mhc_boundary_ideal",
    "kda_in_kernel_l2norm",
    "gdn_projection_overlap",
    "activation_quant",
    "gmm_swiglu_quant",
    "moe_tail_residual",
    "tp_mc2_overlap",
    "indexer_online_topk",
    "quantized_allreduce",
    "pcp_w8a8_quantized_allgather",
]


def qualified_force_eplb_mode(
    arch: str, moe: bool, sp: bool, tp: int, dp: int, ep: int, dcp: int, pcp: int, *, expert_tp: int,
) -> ForceEplbMode:
    if not moe or not force_eplb_communicator_eligible(
        tp=tp, dp=dp, ep=ep, dcp=dcp, pcp=pcp, expert_tp=expert_tp,
    ):
        return "off"
    arch = arch.upper()
    if arch == "A3" or (arch == "A2" and tp == pcp == 1 and dp == ep and not sp):
        return "dp_ep"
    if arch == "A5" and ep % tp == 0:
        if sp and tp > 1:
            return "sp_mc2"
        if dp == 1 and ep == tp:
            return "mc2_tp"
        if dp * pcp > 1:
            return "dp_ep"
    return "off"


@dataclass(frozen=True, slots=True)
class ResolvedFeatureState:
    """Single immutable audit record for one framework feature's resolution outcome."""

    feature_id: str
    state: FeatureStateKind
    reason: str
    source_layer: FeatureSourceLayer
    maturity: StackBindingMaturity
    evidence_ops: tuple[str, ...] = ()
    upstream_ref: str = ""

    def __post_init__(self) -> None:
        if not self.feature_id:
            raise ValueError("feature_state_empty_id")
        if self.state == "rejected" and not self.reason:
            raise ValueError(f"rejected_feature_requires_reason:{self.feature_id}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "evidence_ops": encode(self.evidence_ops),
            "feature_id": encode(self.feature_id),
            "maturity": encode(self.maturity),
            "reason": encode(self.reason),
            "source_layer": encode(self.source_layer),
            "state": encode(self.state),
            "upstream_ref": encode(self.upstream_ref),
        }


# ---------------------------------------------------------------------------
# Seven Typed Per-Domain Feature Sub-Configs (ZERO untyped dict escape hatches)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphCaptureFeatureConfig:
    """Resolved graph capture and compile settings for a single step."""

    capture_mode: Literal["NONE", "PIECEWISE", "FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE"] = "NONE"
    enable_torch_compile: bool = False
    enable_npugraph_ex: bool = False
    breakable_cudagraph: bool = False
    capture_buckets: tuple[int, ...] = ()
    splitting_ops: tuple[str, ...] = ()
    eager_dp_dummy_run: bool = False
    raw_eager_baseline: bool = False
    decode_capture_request_sizes: tuple[int, ...] = ()
    piecewise_capture_buckets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.capture_mode not in {"NONE", "PIECEWISE", "FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE"}:
            raise ValueError(f"unsupported_capture_mode:{self.capture_mode}")
        if self.raw_eager_baseline and (self.capture_mode != "NONE" or self.enable_torch_compile):
            raise ValueError("raw_eager_forbids_graph_capture_or_compile")
        if self.breakable_cudagraph and self.enable_npugraph_ex:
            raise ValueError("breakable_cudagraph_forbids_npugraph_ex")

    def step_uses_graph_replay(self, phase: StepPhase) -> bool:
        """Return replay eligibility for the resolved step."""
        return self.capture_mode in {"FULL", "FULL_AND_PIECEWISE", "PIECEWISE"} or (
            self.capture_mode == "DECODE_ONLY_GRAPH_CAPTURE" and phase == "decode"
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "breakable_cudagraph": encode(self.breakable_cudagraph),
            "capture_buckets": encode(self.capture_buckets),
            "capture_mode": encode(self.capture_mode),
            "decode_capture_request_sizes": encode(self.decode_capture_request_sizes),
            "eager_dp_dummy_run": encode(self.eager_dp_dummy_run),
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "piecewise_capture_buckets": encode(self.piecewise_capture_buckets),
            "raw_eager_baseline": encode(self.raw_eager_baseline),
            "splitting_ops": encode(self.splitting_ops),
        }


@dataclass(frozen=True, slots=True)
class ParallelShardingFeatureConfig:
    """Resolved sequence parallelism, context parallelism, and quantized all-reduce."""

    sp_enabled: bool = False  # FlashComm1 / sequence_parallel
    pcp_o_proj_weight_sharding: bool = False
    pcp_decode_request_sharding: bool = False
    pcp_w8a8_quantized_allgather: bool = False
    dsv41_pcp_c2_ring_gather: bool = False
    kda_pcp_head_sharding: bool = False
    universal_dcp_query_gather: bool = False
    sfa_dcp_sharded_indexer: bool = False
    dcp_q_replicate: bool = False
    cp_kv_cache_interleave_size: int = 0
    quantized_allreduce_dtype: QuantAllReduceDtype = "none"
    quantized_allreduce_min_numel: int = 0
    replicated_sp_dense_ffn: bool = False

    def __post_init__(self) -> None:
        # Upstream vllm-ascend@0744daa ascend_config.py:874-885 hard mutex!
        if self.sp_enabled and self.quantized_allreduce_dtype != "none":
            raise ValueError("sp_mutually_exclusive_with_quantized_allreduce")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cp_kv_cache_interleave_size": encode(self.cp_kv_cache_interleave_size),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "dsv41_pcp_c2_ring_gather": encode(self.dsv41_pcp_c2_ring_gather),
            "kda_pcp_head_sharding": encode(self.kda_pcp_head_sharding),
            "pcp_decode_request_sharding": encode(self.pcp_decode_request_sharding),
            "pcp_o_proj_weight_sharding": encode(self.pcp_o_proj_weight_sharding),
            "pcp_w8a8_quantized_allgather": encode(self.pcp_w8a8_quantized_allgather),
            "quantized_allreduce_dtype": encode(self.quantized_allreduce_dtype),
            "quantized_allreduce_min_numel": encode(self.quantized_allreduce_min_numel),
            "replicated_sp_dense_ffn": encode(self.replicated_sp_dense_ffn),
            "sfa_dcp_sharded_indexer": encode(self.sfa_dcp_sharded_indexer),
            "sp_enabled": encode(self.sp_enabled),
            "universal_dcp_query_gather": encode(self.universal_dcp_query_gather),
        }


@dataclass(frozen=True, slots=True)
class ResolvedMoeComm:
    enable_fused_mc2: Literal[0, 1, 2, 3]
    mega_moe_supported: bool


@dataclass(frozen=True, slots=True)
class MoeRoutingFeatureConfig:
    """Single source for MC2, MegaMoE, MSO, EPLB, Force-EPLB & ep_alltoall (closes FF-04/19/24, PURE-010)."""

    moe_comm_policy: MoeCommPolicy = "auto"
    enable_fused_mc2: Literal[0, 1, 2, 3] = 0
    enable_prefill_mc2: bool = False
    mc2_comm_alg: Literal["default", "hierarchy", "fullmesh_v2"] = "default"
    multistream_overlap_shared_expert: bool = False
    enable_shared_expert_dp: bool = False
    dynamic_mc2_dispatch: bool = False
    eplb_mode: EplbMode = "off"
    num_redundant_experts: int = 0
    force_eplb_mode: ForceEplbMode = "off"
    # PURE-010 structural lock: SP force-EPLB NEVER leaks onto draft/MTP token_shards=1 layers!
    force_eplb_applies_to_draft: Literal[False] = False
    eplb_peak_to_avg: float = 1.0
    ep_alltoall_enabled: bool = False
    ep_ranks_per_node: int = 0

    def __post_init__(self) -> None:
        # Upstream vllm-ascend@0744daa ascend_config.py:923-928,1106 hard mutexes!
        if self.enable_fused_mc2 != 0 and self.multistream_overlap_shared_expert:
            raise ValueError("enable_fused_mc2_mutually_exclusive_with_mso_shared_expert")
        if self.enable_fused_mc2 != 0 and self.mc2_comm_alg == "hierarchy":
            raise ValueError("enable_fused_mc2_mutually_exclusive_with_hierarchy_mc2")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dynamic_mc2_dispatch": encode(self.dynamic_mc2_dispatch),
            "enable_fused_mc2": encode(self.enable_fused_mc2),
            "enable_prefill_mc2": encode(self.enable_prefill_mc2),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "ep_alltoall_enabled": encode(self.ep_alltoall_enabled),
            "ep_ranks_per_node": encode(self.ep_ranks_per_node),
            "eplb_mode": encode(self.eplb_mode),
            "eplb_peak_to_avg": encode(self.eplb_peak_to_avg),
            "force_eplb_applies_to_draft": encode(self.force_eplb_applies_to_draft),
            "force_eplb_mode": encode(self.force_eplb_mode),
            "mc2_comm_alg": encode(self.mc2_comm_alg),
            "moe_comm_policy": encode(self.moe_comm_policy),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "num_redundant_experts": encode(self.num_redundant_experts),
        }


@dataclass(frozen=True, slots=True)
class FusionPassFeatureConfig:
    """Closed typed controls for every graph-rewrite & kernel fusion feature (closes FF-02/03/05/07/26, PURE-002/008/011)."""

    resource_fusion: bool = True
    add_rmsnorm_quant: bool = False
    # PURE-011 structural lock: fused add_rmsnorm_quant MUST delete absorbed residual_add atomically!
    add_rmsnorm_quant_must_delete_residual: bool = True
    unit_offset_rmsnorm: bool = False
    fp32_residual_norm: bool = False
    mla_prolog_enabled: bool = False
    mla_prolog_keep_prefill_weights: bool = False
    qkv_norm_rope: bool = False
    qkv_norm_rope_require_mrope_only: bool = False
    attn_res_prefix: bool = False
    mhc_boundary_mode: MhcBoundaryMode = "none"
    low_rank_hc_aux_overlap: bool = False
    kda_in_kernel_l2norm: bool = False
    gdn_projection_multistream_overlap: bool = False
    gdn_prefill_chunk_size: Literal[32, 64] = 64
    recurrent_decode_native_kda: bool = False
    recurrent_decode_native_gdn: bool = False
    activation_quant: bool = False
    gmm_swiglu_quant: bool = False
    moe_tail_residual: bool = False
    tp_mc2_overlap: bool = False
    indexer_online_ub_topk: bool = False
    mqsmla_dsl_544_320: bool = False
    csa2_indexer_epilogue: bool = False
    enabled_passes: tuple[_LegacyPassId, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_quant": encode(self.activation_quant),
            "add_rmsnorm_quant": encode(self.add_rmsnorm_quant),
            "add_rmsnorm_quant_must_delete_residual": encode(self.add_rmsnorm_quant_must_delete_residual),
            "attn_res_prefix": encode(self.attn_res_prefix),
            "csa2_indexer_epilogue": encode(self.csa2_indexer_epilogue),
            "enabled_passes": encode(self.enabled_passes),
            "fp32_residual_norm": encode(self.fp32_residual_norm),
            "gdn_prefill_chunk_size": encode(self.gdn_prefill_chunk_size),
            "gdn_projection_multistream_overlap": encode(self.gdn_projection_multistream_overlap),
            "gmm_swiglu_quant": encode(self.gmm_swiglu_quant),
            "indexer_online_ub_topk": encode(self.indexer_online_ub_topk),
            "kda_in_kernel_l2norm": encode(self.kda_in_kernel_l2norm),
            "low_rank_hc_aux_overlap": encode(self.low_rank_hc_aux_overlap),
            "mhc_boundary_mode": encode(self.mhc_boundary_mode),
            "mla_prolog_enabled": encode(self.mla_prolog_enabled),
            "mla_prolog_keep_prefill_weights": encode(self.mla_prolog_keep_prefill_weights),
            "moe_tail_residual": encode(self.moe_tail_residual),
            "mqsmla_dsl_544_320": encode(self.mqsmla_dsl_544_320),
            "qkv_norm_rope": encode(self.qkv_norm_rope),
            "qkv_norm_rope_require_mrope_only": encode(self.qkv_norm_rope_require_mrope_only),
            "recurrent_decode_native_gdn": encode(self.recurrent_decode_native_gdn),
            "recurrent_decode_native_kda": encode(self.recurrent_decode_native_kda),
            "resource_fusion": encode(self.resource_fusion),
            "tp_mc2_overlap": encode(self.tp_mc2_overlap),
            "unit_offset_rmsnorm": encode(self.unit_offset_rmsnorm),
        }


@dataclass(frozen=True, slots=True)
class SpeculativeRecurrentFeatureConfig:
    """Single source for speculative decoding, RecoverSSM, WY-Cube & Mamba/GDN cache alignment (closes FF-06/22/28)."""

    method: SpeculativeMethod | Literal["custom"] = "none"
    draft_mode: SpeculativeDraftMode = ""
    num_speculative_tokens: int = 0
    draft_tp: int = 1
    draft_max_model_len: int = 0
    draft_enforce_eager: bool = False
    recover_ssm_enabled: bool = False
    async_recover_ssm_commit: bool = False
    wy_cube_speculative_verify: bool = False
    mamba_cache_mode: MambaCacheMode = "none"
    mamba_cache_dtype: MambaCacheDtype = "auto"
    mamba_ssm_cache_dtype: MambaCacheDtype = "auto"
    gdn_internal_prefill_checkpoints: bool = False
    latent_moe_dspark_c8_mla: bool = False
    mrv2_enabled: bool = True
    ngram_history_window: int = 0
    prompt_lookup_min: int = 0
    prompt_lookup_max: int = 0
    use_eagle_block_drop: bool = False
    num_hash_lookahead_tokens: int = 0

    def __post_init__(self) -> None:
        if not is_format_token(self.mamba_cache_dtype) or self.mamba_cache_dtype not in _MAMBA_CACHE_DTYPES:
            raise ModelingError(f"invalid_mamba_cache_dtype:{self.mamba_cache_dtype!r}")
        if not is_format_token(self.mamba_ssm_cache_dtype) or self.mamba_ssm_cache_dtype not in _MAMBA_CACHE_DTYPES:
            raise ModelingError(f"invalid_mamba_ssm_cache_dtype:{self.mamba_ssm_cache_dtype!r}")
        # Upstream vllm-ascend@0744daa RecoverSSM & FF-28 WY-Cube invariants!
        if self.recover_ssm_enabled and self.num_speculative_tokens <= 0:
            raise ValueError("recover_ssm_requires_speculative_tokens_gt_0")
        if self.wy_cube_speculative_verify and not self.recover_ssm_enabled:
            raise ValueError("wy_cube_speculative_verify_requires_recover_ssm_enabled")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "async_recover_ssm_commit": encode(self.async_recover_ssm_commit),
            "draft_enforce_eager": encode(self.draft_enforce_eager),
            "draft_max_model_len": encode(self.draft_max_model_len),
            "draft_mode": encode(self.draft_mode),
            "draft_tp": encode(self.draft_tp),
            "gdn_internal_prefill_checkpoints": encode(self.gdn_internal_prefill_checkpoints),
            "latent_moe_dspark_c8_mla": encode(self.latent_moe_dspark_c8_mla),
            "mamba_cache_dtype": encode(self.mamba_cache_dtype),
            "mamba_cache_mode": encode(self.mamba_cache_mode),
            "mamba_ssm_cache_dtype": encode(self.mamba_ssm_cache_dtype),
            "method": encode(self.method),
            "mrv2_enabled": encode(self.mrv2_enabled),
            "ngram_history_window": encode(self.ngram_history_window),
            "num_hash_lookahead_tokens": encode(self.num_hash_lookahead_tokens),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "prompt_lookup_max": encode(self.prompt_lookup_max),
            "prompt_lookup_min": encode(self.prompt_lookup_min),
            "recover_ssm_enabled": encode(self.recover_ssm_enabled),
            "use_eagle_block_drop": encode(self.use_eagle_block_drop),
            "wy_cube_speculative_verify": encode(self.wy_cube_speculative_verify),
        }


@dataclass(frozen=True, slots=True)
class ServingAndOffloadFeatureConfig:
    """Unified serving, prefix cache, PD transfer, offload & weight layout controls (closes FF-13/22/27)."""

    enable_chunked_prefill: bool = True
    # Single truth replacing split `prefix_cache_mode` vs `enable_prefix_caching` (FF-22)!
    enable_prefix_caching: bool = False
    async_scheduling: bool = False
    use_ubatching: bool = False
    sparse_kv_offload: bool = False
    kv_transfer_connector: ConnectorKind = "none"
    kv_pool_storage: KvPoolStorageLayout = "paged"
    enable_kv_nz: bool = False
    weight_nz_mode: Literal[0, 1] = 1
    recompute_scheduler_enable: bool = False
    offload_policy: OffloadPolicySpec = field(default_factory=OffloadPolicySpec)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "async_scheduling": encode(self.async_scheduling),
            "enable_chunked_prefill": encode(self.enable_chunked_prefill),
            "enable_kv_nz": encode(self.enable_kv_nz),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "kv_pool_storage": encode(self.kv_pool_storage),
            "kv_transfer_connector": encode(self.kv_transfer_connector),
            "offload_policy": encode(self.offload_policy),
            "recompute_scheduler_enable": encode(self.recompute_scheduler_enable),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "use_ubatching": encode(self.use_ubatching),
            "weight_nz_mode": encode(self.weight_nz_mode),
        }


@dataclass(frozen=True, slots=True)
class DiffusionFeatureConfig:
    """Unified diffusion/DiT schema replacing incompatible dit.py vs DiffusionNativeStackAdapter dicts (closes FF-14)."""

    infer_steps: int = 50
    ulysses_degree: int = 1
    ring_degree: int = 1
    cfg_parallel: bool = False
    cfg_branches: int = 2
    dit_cache_method: Literal["none", "teacache", "step_cache", "taylorseer"] = "none"
    teacache_rel_l1_thresh: float = 0.0
    teacache_warmup_steps: int = 0
    step_cache_interval: int = 0
    sparse_attention_op: Literal[
        "none", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"
    ] = "none"
    sparse_attention_block_size: int = 0
    sparse_attention_keep_blocks: int = 0
    use_laurel: bool = False
    laurel_low_rank: int = 0
    use_mxfp4_quant_46: bool = False
    use_adalayernorm_v2: bool = False
    use_norm_rope_concat: bool = False
    use_eagle_ffn_v2: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cfg_branches": encode(self.cfg_branches),
            "cfg_parallel": encode(self.cfg_parallel),
            "dit_cache_method": encode(self.dit_cache_method),
            "infer_steps": encode(self.infer_steps),
            "laurel_low_rank": encode(self.laurel_low_rank),
            "ring_degree": encode(self.ring_degree),
            "sparse_attention_block_size": encode(self.sparse_attention_block_size),
            "sparse_attention_keep_blocks": encode(self.sparse_attention_keep_blocks),
            "sparse_attention_op": encode(self.sparse_attention_op),
            "step_cache_interval": encode(self.step_cache_interval),
            "teacache_rel_l1_thresh": encode(self.teacache_rel_l1_thresh),
            "teacache_warmup_steps": encode(self.teacache_warmup_steps),
            "ulysses_degree": encode(self.ulysses_degree),
            "use_adalayernorm_v2": encode(self.use_adalayernorm_v2),
            "use_eagle_ffn_v2": encode(self.use_eagle_ffn_v2),
            "use_laurel": encode(self.use_laurel),
            "use_mxfp4_quant_46": encode(self.use_mxfp4_quant_46),
            "use_norm_rope_concat": encode(self.use_norm_rope_concat),
        }


@dataclass(frozen=True, slots=True)
class AbiPinBinding:
    selector: str
    abi_id: KernelId
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"selector": encode(self.selector), "abi_id": encode(self.abi_id)}


@dataclass(frozen=True, slots=True)
class ShapeDimExtent:
    axis: AxisName
    extent: int
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"axis": encode(self.axis), "extent": encode(self.extent)}


@dataclass(frozen=True, slots=True)
class ShapeSignatureBucket:
    dimensions: tuple[ShapeDimExtent, ...] = ()
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"dimensions": encode(self.dimensions)}


@dataclass(frozen=True, slots=True)
class RegionConcurrencyPair:
    first: RegionId
    second: RegionId
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"first": encode(self.first), "second": encode(self.second)}


@dataclass(frozen=True, slots=True)
class StreamForkJoinEdge:
    source: RegionId
    target: RegionId
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"source": encode(self.source), "target": encode(self.target)}


@dataclass(frozen=True, slots=True)
class LayerGroupCacheDigest:
    layer_group: LayerGroupId
    sha256: str
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"layer_group": encode(self.layer_group), "sha256": encode(self.sha256)}


@dataclass(frozen=True, slots=True)
class ResolvedFeaturePlan:
    """Single immutable source of truth for ALL framework features resolved at L2."""

    stack_id: str
    feature_track: FeatureTrack
    phase: StepPhase
    role: DeploymentRole
    features: tuple[ResolvedFeatureState, ...]
    capture: GraphCaptureFeatureConfig
    parallel: ParallelShardingFeatureConfig
    moe: MoeRoutingFeatureConfig
    fusions: FusionPassFeatureConfig
    speculative: SpeculativeRecurrentFeatureConfig
    serving: ServingAndOffloadFeatureConfig
    diffusion: Slot[DiffusionFeatureConfig] = field(default_factory=Slot.empty)
    resolved_abi_pins: tuple[AbiPinBinding, ...] = ()
    essence: EngineFeatureEssenceIR = field(kw_only=True)
    schema_version: Literal["sim.feature_plan/1"] = field(init=False, default="sim.feature_plan/1")

    @property
    def enabled_feature_ids(self) -> frozenset[str]:
        return frozenset(f.feature_id for f in self.features if f.state == "enabled")

    @property
    def disabled_feature_ids(self) -> frozenset[str]:
        return frozenset(f.feature_id for f in self.features if f.state == "disabled")

    @property
    def rejected_features(self) -> tuple[ResolvedFeatureState, ...]:
        return tuple(f for f in self.features if f.state == "rejected")

    @property
    def feature_plan_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture": encode(self.capture),
            "diffusion": encode(self.diffusion),
            "essence": encode(self.essence),
            "feature_track": encode(self.feature_track),
            "features": encode(self.features),
            "fusions": encode(self.fusions),
            "moe": encode(self.moe),
            "parallel": encode(self.parallel),
            "phase": encode(self.phase),
            "resolved_abi_pins": encode(self.resolved_abi_pins),
            "role": encode(self.role),
            "schema_version": encode(self.schema_version),
            "serving": encode(self.serving),
            "speculative": encode(self.speculative),
            "stack_id": encode(self.stack_id),
        }


# ---------------------------------------------------------------------------
# Executed Feature Receipt (Attached to EvaluatedOriginReceipt — ZERO REPORT_DESYNC!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FeatureExecutionEntry:
    """Causal execution evidence for one framework feature in EvaluatedOriginReceipt."""

    feature_id: str
    declared_state: FeatureStateKind
    executed: bool
    evidence_op_keys: tuple[OccurrenceKey, ...] = ()
    eliminated_logical_op_count: int = 0
    added_physical_op_count: int = 0
    rewritten_op_count: int = 0
    unmatched_reason: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "added_physical_op_count": encode(self.added_physical_op_count),
            "declared_state": encode(self.declared_state),
            "eliminated_logical_op_count": encode(self.eliminated_logical_op_count),
            "evidence_op_keys": encode(self.evidence_op_keys),
            "executed": encode(self.executed),
            "feature_id": encode(self.feature_id),
            "rewritten_op_count": encode(self.rewritten_op_count),
            "unmatched_reason": encode(self.unmatched_reason),
        }


@dataclass(frozen=True, slots=True)
class FeatureExecutionReceipt:
    """Immutable post-evaluation rollup attached to EvaluatedOriginReceipt (closes FF-08 / R3-01..18)."""

    feature_plan_sha256: str
    stack_id: str
    feature_track: FeatureTrack
    phase: StepPhase
    role: DeploymentRole
    entries: tuple[FeatureExecutionEntry, ...]
    schema_version: Literal["sim.feature_receipt/1"] = field(
        init=False, default="sim.feature_receipt/1"
    )

    @property
    def executed_feature_ids(self) -> frozenset[str]:
        return frozenset(e.feature_id for e in self.entries if e.executed)

    @property
    def declared_but_unexecuted_ids(self) -> frozenset[str]:
        return frozenset(
            e.feature_id for e in self.entries if e.declared_state == "enabled" and not e.executed
        )

    @property
    def receipt_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "entries": encode(self.entries),
            "feature_plan_sha256": encode(self.feature_plan_sha256),
            "feature_track": encode(self.feature_track),
            "phase": encode(self.phase),
            "role": encode(self.role),
            "schema_version": encode(self.schema_version),
            "stack_id": encode(self.stack_id),
        }


# The live resolver enumerates the legacy pass IDs during the staged cutover.
CanonicalPassId = _LegacyPassId


CoreCaptureMode = Literal["eager", "full", "piecewise", "mixed"]
BucketPaddingPolicy = Literal["none", "next_power_of_two", "fixed_bucket_list", "pad_to_max_batch"]
CaptureEligibilityKind = Literal[
    "all_static_device_ops",
    "static_shapes_no_host_sync",
    "piecewise_cut_at_comm_or_attn",
    "eager_only",
]
CaptureBreakReason = Literal[
    "dynamic_ragged_attention",
    "collective_comm_boundary",
    "host_control_flow_sync",
    "sparse_indexer_topk",
    "recurrent_checkpoint_branch",
]
CaptureBucketUnits = Literal["tokens", "requests", "verify_slots", "latent_tokens"]


@dataclass(frozen=True, slots=True)
class CaptureSegmentKey:
    """Reusable graph capture pool key separated from invocation occurrence (closes DiT 50-step reuse!)."""

    capture_pool_key: str                           # e.g. "dit.denoise.cfg2_h128"
    graph_invocation_id: str                        # e.g. "body.step_0" or "dit.denoise.step_17"
    local_segment_ordinal: int                      # 0, 1, 2, ... monotonically within invocation

    def __post_init__(self) -> None:
        if not self.capture_pool_key or not self.graph_invocation_id or self.local_segment_ordinal < 0:
            raise ValueError("invalid CaptureSegmentKey")

    @property
    def stable_id(self) -> str:
        return f"{self.capture_pool_key}#{self.graph_invocation_id}:{self.local_segment_ordinal}"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_pool_key": encode(self.capture_pool_key),
            "graph_invocation_id": encode(self.graph_invocation_id),
            "local_segment_ordinal": encode(self.local_segment_ordinal),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.capture_pool_key), wire(self.graph_invocation_id), wire(self.local_segment_ordinal))


@dataclass(frozen=True, slots=True)
class CaptureRegion:
    segment_key: CaptureSegmentKey
    member_op_ids: tuple[str, ...]
    mode: CoreCaptureMode
    break_reasons: tuple[CaptureBreakReason, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "break_reasons": encode(self.break_reasons),
            "member_op_ids": encode(self.member_op_ids),
            "mode": encode(self.mode),
            "segment_key": encode(self.segment_key),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.break_reasons), wire(self.member_op_ids), wire(self.mode), wire(self.segment_key))


@dataclass(frozen=True, slots=True)
class CaptureBucketSet:
    """Named phase-agnostic bucket domain (1D buckets + multidimensional VLM/DiT shape signatures)."""

    domain: str                                     # "prefill_tokens" | "decode_requests" | "verify_slots" | "dit_denoise" | "vlm_grid"
    units: CaptureBucketUnits
    buckets: tuple[int, ...] = ()
    shape_signature_buckets: tuple[ShapeSignatureBucket, ...] = ()
    padding: BucketPaddingPolicy = "none"
    verify_stride: int = 1
    max_slots: int | Literal["unbounded"] = "unbounded"
    allow_mixed: bool = False
    allow_ragged: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allow_mixed": encode(self.allow_mixed),
            "allow_ragged": encode(self.allow_ragged),
            "buckets": encode(self.buckets),
            "domain": encode(self.domain),
            "max_slots": encode(self.max_slots),
            "padding": encode(self.padding),
            "shape_signature_buckets": encode(self.shape_signature_buckets),
            "units": encode(self.units),
            "verify_stride": encode(self.verify_stride),
        }


@dataclass(frozen=True, slots=True)
class CaptureBoundaryPolicy:
    """Phase-UNRESTRICTED core capture policy supporting mixed-batch colocated steps & typed predicates."""

    mode: CoreCaptureMode = "eager"
    mode_by_phase: tuple[tuple[Phase, CoreCaptureMode], ...] = ()
    bucket_sets: tuple[CaptureBucketSet, ...] = ()
    region_overrides: tuple[CaptureRegion, ...] = ()
    fallback_mode: Literal["eager", "piecewise", "reject"] = "eager"
    max_concurrent_graphs: int = 1
    eligibility: CaptureEligibilityKind = "all_static_device_ops"
    break_reasons: tuple[CaptureBreakReason, ...] = ()
    enable_compiler_fusion: bool = False

    def __post_init__(self) -> None:
        if self.max_concurrent_graphs < 1:
            raise ValueError("max_concurrent_graphs must be >= 1")
        phases = [p for p, _ in self.mode_by_phase]
        if len(phases) != len(set(phases)):
            raise ValueError("duplicate Phase in CaptureBoundaryPolicy.mode_by_phase")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "break_reasons": encode(self.break_reasons),
            "bucket_sets": encode(self.bucket_sets),
            "eligibility": encode(self.eligibility),
            "enable_compiler_fusion": encode(self.enable_compiler_fusion),
            "fallback_mode": encode(self.fallback_mode),
            "max_concurrent_graphs": encode(self.max_concurrent_graphs),
            "mode": encode(self.mode),
            "mode_by_phase": encode(self.mode_by_phase),
            "region_overrides": encode(self.region_overrides),
        }


@dataclass(frozen=True, slots=True)
class SequenceParallelPolicy:
    enabled: bool = False
    sp_axis: MeshAxisName = "tp"
    pcp_degree: int = 1
    dcp_degree: int = 1
    cp_kv_cache_interleave_size: int = 128
    pcp_decode_request_sharding: bool = False
    dcp_q_replicate: bool = False
    kda_pcp_head_sharding: bool = False
    sfa_dcp_sharded_indexer: bool = False
    replicated_sp_dense_ffn: bool = False

    @classmethod
    def for_ffn_layers(cls, enabled: bool, layers: Iterable[tuple[str, int]]) -> SequenceParallelPolicy:
        """Resolve the dense FFN placement used by the hybrid hyperconnection caller."""
        has_moe = has_dense_hc = False
        if enabled:
            for ffn, hc_mult in layers:
                has_moe |= ffn == "moe"
                has_dense_hc |= ffn == "dense" and hc_mult > 1
        return cls(enabled=enabled, replicated_sp_dense_ffn=has_moe and has_dense_hc)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cp_kv_cache_interleave_size": encode(self.cp_kv_cache_interleave_size),
            "dcp_degree": encode(self.dcp_degree),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "enabled": encode(self.enabled),
            "kda_pcp_head_sharding": encode(self.kda_pcp_head_sharding),
            "pcp_decode_request_sharding": encode(self.pcp_decode_request_sharding),
            "pcp_degree": encode(self.pcp_degree),
            "replicated_sp_dense_ffn": encode(self.replicated_sp_dense_ffn),
            "sfa_dcp_sharded_indexer": encode(self.sfa_dcp_sharded_indexer),
            "sp_axis": encode(self.sp_axis),
        }


@dataclass(frozen=True, slots=True)
class MicrobatchSchedulePolicy:
    """Schedule pipeline stages and dual-stream overlap with independent microbatch counts."""

    pp_microbatches: int = 1
    overlap_microbatches: int = 1
    pp_partition_policy: Literal["lpt_balanced", "chunk_split", "fifo"] = "lpt_balanced"
    pp_microbatch_token_ratios: tuple[float, ...] = ()
    overlap_microbatch_token_ratios: tuple[float, ...] = ()
    overlap_min_tokens_threshold: int = 2
    stream_assignment: tuple[tuple[int, int, str], ...] = ()  # (pp_mb_idx, overlap_mb_idx, stream_domain)
    schedule_kind: Literal["1f1b", "gpipe", "interleaved_1f1b", "dual_stream_overlap"] = "1f1b"

    def __post_init__(self) -> None:
        if self.pp_microbatches < 1 or self.overlap_microbatches < 1:
            raise ValueError("microbatch counts must be >= 1")
        if self.pp_microbatch_token_ratios:
            if len(self.pp_microbatch_token_ratios) != self.pp_microbatches:
                raise ValueError("len(pp_microbatch_token_ratios) must equal pp_microbatches")
            if abs(sum(self.pp_microbatch_token_ratios) - 1.0) > 1e-6:
                raise ValueError("pp_microbatch_token_ratios must sum to 1.0")
        if self.overlap_microbatch_token_ratios:
            if len(self.overlap_microbatch_token_ratios) != self.overlap_microbatches:
                raise ValueError("len(overlap_microbatch_token_ratios) must equal overlap_microbatches")
            if abs(sum(self.overlap_microbatch_token_ratios) - 1.0) > 1e-6:
                raise ValueError("overlap_microbatch_token_ratios must sum to 1.0")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "overlap_microbatch_token_ratios": encode(self.overlap_microbatch_token_ratios),
            "overlap_microbatches": encode(self.overlap_microbatches),
            "overlap_min_tokens_threshold": encode(self.overlap_min_tokens_threshold),
            "pp_microbatch_token_ratios": encode(self.pp_microbatch_token_ratios),
            "pp_microbatches": encode(self.pp_microbatches),
            "pp_partition_policy": encode(self.pp_partition_policy),
            "schedule_kind": encode(self.schedule_kind),
            "stream_assignment": encode(self.stream_assignment),
        }


@dataclass(frozen=True, slots=True)
class StreamCoreBudget:
    """Explicit AIC + AIV core budget & disjoint/shared_cap isolation (required by M7 per-core SRAM sweep)."""

    stream_domain: str
    aic_share: float = 1.0
    aiv_share: float = 1.0
    isolation: Literal["disjoint", "shared_cap"] = "shared_cap"
    aic_core_slice: Slot[tuple[int, int]] = field(default_factory=Slot.empty)
    aiv_core_slice: Slot[tuple[int, int]] = field(default_factory=Slot.empty)

    def __post_init__(self) -> None:
        if not (0.0 <= self.aic_share <= 1.0 and 0.0 <= self.aiv_share <= 1.0):
            raise ValueError("aic_share and aiv_share must be in [0.0, 1.0]")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aic_core_slice": encode(self.aic_core_slice),
            "aic_share": encode(self.aic_share),
            "aiv_core_slice": encode(self.aiv_core_slice),
            "aiv_share": encode(self.aiv_share),
            "isolation": encode(self.isolation),
            "stream_domain": encode(self.stream_domain),
        }


@dataclass(frozen=True, slots=True)
class StreamConcurrencyPolicy:
    max_device_streams: int = 1
    core_budgets: tuple[StreamCoreBudget, ...] = ()
    concurrent_region_pairs: tuple[RegionConcurrencyPair, ...] = ()
    fork_join_edges: tuple[StreamForkJoinEdge, ...] = ()

    def __post_init__(self) -> None:
        if self.max_device_streams < 1:
            raise ValueError("max_device_streams must be >= 1")
        disjoint_aic = sum(b.aic_share for b in self.core_budgets if b.isolation == "disjoint")
        disjoint_aiv = sum(b.aiv_share for b in self.core_budgets if b.isolation == "disjoint")
        if disjoint_aic > 1.0 + 1e-6 or disjoint_aiv > 1.0 + 1e-6:
            raise ValueError("disjoint StreamCoreBudget shares must sum to <= 1.0")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "concurrent_region_pairs": encode(self.concurrent_region_pairs),
            "core_budgets": encode(self.core_budgets),
            "fork_join_edges": encode(self.fork_join_edges),
            "max_device_streams": encode(self.max_device_streams),
        }


@dataclass(frozen=True, slots=True)
class ExpertPlacementPolicy:
    """Real integer expert_slot_map EPLB policy (zero vendor ep_alltoall/force_eplb names; zero 0.35 damping)."""

    ep_width: int = 1
    expert_tp_width: int = 1
    moe_dispatch_transport: Literal[
        "alltoall_standard", "fused_dispatch_combine", "direct_rdma_dispatch", "hybrid"
    ] = "alltoall_standard"
    fused_dispatch_combine_level: int = 0
    dispatch_comm_alg: Literal["auto", "fullmesh", "hierarchy"] = "auto"
    enable_prefill_fused_dispatch: bool = False
    enable_dynamic_rebalance: bool = False
    rebalance_applies_to_draft: bool = False        # Preserves PURE-010 invariant!
    routing_skew_override: Literal["none", "balanced_synthetic", "measured_profile"] = "none"
    replica_dispatch_policy: Literal["uniform_split", "locality_first", "hashed_round_robin"] = "locality_first"
    expert_slot_map: tuple[tuple[int, ...], ...] = ()
    redundant_experts_per_rank: int = 0
    rebalance_epoch_steps: int = 0
    shared_expert_dp: bool = False
    token_dispatch_chunk_size: int = 0

    def __post_init__(self) -> None:
        if self.ep_width < 1 or self.expert_tp_width < 1:
            raise ValueError("ep_width and expert_tp_width must be >= 1")
        if self.expert_slot_map and len(self.expert_slot_map) != self.ep_width:
            raise ValueError(f"len(expert_slot_map)={len(self.expert_slot_map)} != ep_width={self.ep_width}")
        if self.fused_dispatch_combine_level != 0 and self.dispatch_comm_alg == "hierarchy":
            raise ValueError("fused_dispatch_combine_level != 0 forbids hierarchy dispatch_comm_alg")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dispatch_comm_alg": encode(self.dispatch_comm_alg),
            "enable_dynamic_rebalance": encode(self.enable_dynamic_rebalance),
            "enable_prefill_fused_dispatch": encode(self.enable_prefill_fused_dispatch),
            "ep_width": encode(self.ep_width),
            "expert_slot_map": encode(self.expert_slot_map),
            "expert_tp_width": encode(self.expert_tp_width),
            "fused_dispatch_combine_level": encode(self.fused_dispatch_combine_level),
            "moe_dispatch_transport": encode(self.moe_dispatch_transport),
            "rebalance_applies_to_draft": encode(self.rebalance_applies_to_draft),
            "rebalance_epoch_steps": encode(self.rebalance_epoch_steps),
            "redundant_experts_per_rank": encode(self.redundant_experts_per_rank),
            "replica_dispatch_policy": encode(self.replica_dispatch_policy),
            "routing_skew_override": encode(self.routing_skew_override),
            "shared_expert_dp": encode(self.shared_expert_dp),
            "token_dispatch_chunk_size": encode(self.token_dispatch_chunk_size),
        }


@dataclass(frozen=True, slots=True)
class PhysicalTensorLayoutPolicy:
    weight_layout: StorageLayoutKind = "ND"
    kv_layout: StorageLayoutKind = "ND"
    activation_layout: StorageLayoutKind = "ND"
    fractal_c0_elements: int = 16
    transform_op: QuantTransformOp = "none"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_layout": encode(self.activation_layout),
            "fractal_c0_elements": encode(self.fractal_c0_elements),
            "kv_layout": encode(self.kv_layout),
            "transform_op": encode(self.transform_op),
            "weight_layout": encode(self.weight_layout),
        }


@dataclass(frozen=True, slots=True)
class KvTransferTransportSpec:
    protocol: KvTransferProtocol = KvTransferProtocol.NONE
    layerwise_pipeline: bool = False
    staging_mode: Literal["direct_hbm", "host_pinned_ring", "async_double_buffer"] = "direct_hbm"
    zero_copy_rdma: bool = True

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layerwise_pipeline": encode(self.layerwise_pipeline),
            "protocol": encode(self.protocol),
            "staging_mode": encode(self.staging_mode),
            "zero_copy_rdma": encode(self.zero_copy_rdma),
        }


@dataclass(frozen=True, slots=True)
class KvCacheExecutionPolicy:
    kv_quant_format_id: str = "BF16"
    index_quant_format_id: str = "NONE"
    block_size: int = 128
    enable_prefix_caching: bool = False
    enable_kv_nz: bool = False
    kv_pool_storage: KvPoolStorageLayout = "paged"
    kv_transfer: KvTransferTransportSpec = field(default_factory=KvTransferTransportSpec)
    kvpp_group_size: int = 1
    host_table_offload_mode: Literal["none", "hbm_resident", "host_ddr_shared", "host_ddr_no_dedup"] = "none"
    host_table_transfer_mode: Literal["sync", "async_prefetch"] = "async_prefetch"
    enable_chunked_prefill: bool = True
    async_scheduling: bool = False
    recompute_scheduler_enable: bool = False        # Required by MX-07 qualification!
    cache_abi_digests_by_layer_group: tuple[LayerGroupCacheDigest, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "async_scheduling": encode(self.async_scheduling),
            "block_size": encode(self.block_size),
            "cache_abi_digests_by_layer_group": encode(self.cache_abi_digests_by_layer_group),
            "enable_chunked_prefill": encode(self.enable_chunked_prefill),
            "enable_kv_nz": encode(self.enable_kv_nz),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "host_table_offload_mode": encode(self.host_table_offload_mode),
            "host_table_transfer_mode": encode(self.host_table_transfer_mode),
            "index_quant_format_id": encode(self.index_quant_format_id),
            "kv_pool_storage": encode(self.kv_pool_storage),
            "kv_quant_format_id": encode(self.kv_quant_format_id),
            "kv_transfer": encode(self.kv_transfer),
            "kvpp_group_size": encode(self.kvpp_group_size),
            "recompute_scheduler_enable": encode(self.recompute_scheduler_enable),
        }


@dataclass(frozen=True, slots=True)
class SpeculativeExecutionPolicy:
    """Separates verify_query_tokens, max_commit_depth, and draft_sequential_steps (closes 14-node 3.75x bug!)."""

    method: Literal[
        "none", "mtp", "eagle", "eagle3", "dflash", "dflash2", "ngram", "dspark", "draft_model", "custom",
    ] = "none"
    draft_mode: SpeculativeDraftMode = ""
    num_speculative_tokens: int = 0                 # tree_depth / chain k
    verify_tree_non_root_nodes: int = 0             # 14 for full binary depth-3 tree -> verify_query_tokens = 15
    tree_parent_indices: tuple[int, ...] = ()       # Explicit parent graph for tree verification masks
    draft_sequential_steps: int = 0                 # Sequential draft passes (defaults to num_speculative_tokens)
    acceptance_mode: Literal["conditional", "uniform_geometric"] = "conditional"
    conditional_accept_probs: tuple[float, ...] = ()
    uniform_alpha: float = 0.0
    use_eagle_block_drop: bool = False
    num_hash_lookahead_tokens: int = 0
    prompt_lookup_min_max: tuple[int, int] = (0, 0)
    recurrent_checkpoint_mode: Literal["none", "copy_on_verify", "prefix_aligned_snapshot"] = "none"
    recover_recurrent_state_enabled: bool = False
    cube_speculative_verify: bool = False

    def __post_init__(self) -> None:
        if self.num_speculative_tokens < 0 or self.verify_tree_non_root_nodes < 0:
            raise ValueError("speculative token/node counts must be >= 0")
        if (
            self.method != "none"
            and self.num_speculative_tokens > 0
            and self.acceptance_mode == "conditional"
            and len(self.conditional_accept_probs) != self.num_speculative_tokens
        ):
            raise ValueError(
                "conditional acceptance requires len(conditional_accept_probs) == num_speculative_tokens"
            )
        if self.recover_recurrent_state_enabled and self.num_speculative_tokens == 0:
            raise ValueError("recover_recurrent_state_enabled requires num_speculative_tokens > 0")
        if self.cube_speculative_verify and not self.recover_recurrent_state_enabled:
            raise ValueError("cube_speculative_verify requires recover_recurrent_state_enabled=True")

    @property
    def verify_query_tokens(self) -> int:
        return 1 + (self.verify_tree_non_root_nodes or self.num_speculative_tokens)

    @property
    def max_commit_depth(self) -> int:
        return 1 + self.num_speculative_tokens

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "acceptance_mode": encode(self.acceptance_mode),
            "conditional_accept_probs": encode(self.conditional_accept_probs),
            "cube_speculative_verify": encode(self.cube_speculative_verify),
            "draft_mode": encode(self.draft_mode),
            "draft_sequential_steps": encode(self.draft_sequential_steps),
            "method": encode(self.method),
            "num_hash_lookahead_tokens": encode(self.num_hash_lookahead_tokens),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "prompt_lookup_min_max": encode(self.prompt_lookup_min_max),
            "recover_recurrent_state_enabled": encode(self.recover_recurrent_state_enabled),
            "recurrent_checkpoint_mode": encode(self.recurrent_checkpoint_mode),
            "tree_parent_indices": encode(self.tree_parent_indices),
            "uniform_alpha": encode(self.uniform_alpha),
            "use_eagle_block_drop": encode(self.use_eagle_block_drop),
            "verify_tree_non_root_nodes": encode(self.verify_tree_non_root_nodes),
        }


@dataclass(frozen=True, slots=True)
class QuantizedCommPolicy:
    """Whole-tensor block-scale wire-savings oracle across ALL collectives (closes R1-10 / CE-2!)."""

    allreduce_format: Slot[QuantFormatSpec] = field(default_factory=Slot.empty)
    allgather_format: Slot[QuantFormatSpec] = field(default_factory=Slot.empty)
    reduce_scatter_format: Slot[QuantFormatSpec] = field(default_factory=Slot.empty)
    alltoall_format: Slot[QuantFormatSpec] = field(default_factory=Slot.empty)
    wire_scale_axis: Literal["per_tensor", "per_row", "per_group"] = "per_group"
    packet_min_bytes: int = 64
    co_packed_payload_and_scale: bool = False       # False => bill separate 64B frames (128 B vs 80 B @ width 40!)

    def wire_bytes_for_shape(self, shape: tuple[int, ...], fmt: QuantFormatSpec) -> int:
        payload_b, scale_b, _ = fmt.physical_bytes(shape)
        if payload_b == 0 and scale_b == 0:
            return 0
        if self.co_packed_payload_and_scale or scale_b == 0:
            return max(self.packet_min_bytes, payload_b + scale_b)
        return max(self.packet_min_bytes, payload_b) + max(self.packet_min_bytes, scale_b)

    def satisfies_wire_savings(
        self,
        shape: tuple[int, ...],
        input_fmt: QuantFormatSpec,
        wire_fmt: QuantFormatSpec,
    ) -> bool:
        return self.wire_bytes_for_shape(shape, wire_fmt) < self.wire_bytes_for_shape(shape, input_fmt)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allgather_format": encode(self.allgather_format),
            "allreduce_format": encode(self.allreduce_format),
            "alltoall_format": encode(self.alltoall_format),
            "co_packed_payload_and_scale": encode(self.co_packed_payload_and_scale),
            "packet_min_bytes": encode(self.packet_min_bytes),
            "reduce_scatter_format": encode(self.reduce_scatter_format),
            "wire_scale_axis": encode(self.wire_scale_axis),
        }


@dataclass(frozen=True, slots=True)
class DiffusionExecutionPolicy:
    enabled: bool = False
    infer_steps: int = 1
    ulysses_degree: int = 1
    ring_degree: int = 1
    cfg_degree: int = 1
    cfg_branches: int = 1
    dit_cache_method: Literal["none", "teacache", "taylorseer", "first_block_cache"] = "none"
    sparse_attention_kind: Literal["none", "block_sparse", "radial", "sage"] = "none"
    adaln_fused: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "adaln_fused": encode(self.adaln_fused),
            "cfg_branches": encode(self.cfg_branches),
            "cfg_degree": encode(self.cfg_degree),
            "dit_cache_method": encode(self.dit_cache_method),
            "enabled": encode(self.enabled),
            "infer_steps": encode(self.infer_steps),
            "ring_degree": encode(self.ring_degree),
            "sparse_attention_kind": encode(self.sparse_attention_kind),
            "ulysses_degree": encode(self.ulysses_degree),
        }


_CorePassId = Literal[
    "add_rmsnorm_quant",
    "mla_prolog_fusion",
    "qkv_norm_rope",
    "swiglu_epilogue",
    "mhc_sinkhorn_boundary",
    "gdn_chunk_prefill",
    "recurrent_decode_native",
    "dsa_indexer_epilogue",
    "flatquant_kronecker_fusion",
    "resource_stream_overlap",
]


@dataclass(frozen=True, slots=True)
class _FusionPassPolicyFields:
    enabled_passes: SortedLabels[_CorePassId] = SortedLabels()
    gdn_prefill_chunk_size: int = 64
    sparse_indexer_topk: int = 0
    sparse_indexer_recall_floor: float = 0.99


@dataclass(frozen=True, slots=True, init=False)
class FusionPassPolicy(_FusionPassPolicyFields):

    def __init__(
        self,
        enabled_passes: Iterable[_CorePassId] = (),
        gdn_prefill_chunk_size: int = 64,
        sparse_indexer_topk: int = 0,
        sparse_indexer_recall_floor: float = 0.99,
    ) -> None:
        _FusionPassPolicyFields.__init__(
            self,
            enabled_passes=SortedLabels(enabled_passes),
            gdn_prefill_chunk_size=gdn_prefill_chunk_size,
            sparse_indexer_topk=sparse_indexer_topk,
            sparse_indexer_recall_floor=sparse_indexer_recall_floor,
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "enabled_passes": encode(self.enabled_passes),
            "gdn_prefill_chunk_size": encode(self.gdn_prefill_chunk_size),
            "sparse_indexer_recall_floor": encode(self.sparse_indexer_recall_floor),
            "sparse_indexer_topk": encode(self.sparse_indexer_topk),
        }


@dataclass(frozen=True, slots=True)
class SubgraphRegion:
    region_id: str
    hook_id: str
    op_ids: tuple[str, ...]
    input_port_ids: tuple[str, ...]
    output_port_ids: tuple[str, ...]
    state_effects: tuple[StateEffect, ...] = ()
    capture_key: Slot[CaptureSegmentKey] = field(default_factory=Slot.empty)
    fusion_group_id: str = ""


@dataclass(frozen=True, slots=True)
class EngineFeatureEssenceIR:
    """Pure, mechanism-centric root policy IR with cross-policy __post_init__ invariant validation."""

    sharding: PerLinearShardingPolicy = field(default_factory=PerLinearShardingPolicy)
    capture: CaptureBoundaryPolicy = field(default_factory=CaptureBoundaryPolicy)
    sequence_parallel: SequenceParallelPolicy = field(default_factory=SequenceParallelPolicy)
    microbatch: MicrobatchSchedulePolicy = field(default_factory=MicrobatchSchedulePolicy)
    concurrency: StreamConcurrencyPolicy = field(default_factory=StreamConcurrencyPolicy)
    expert_placement: ExpertPlacementPolicy = field(default_factory=ExpertPlacementPolicy)
    tensor_layout: PhysicalTensorLayoutPolicy = field(default_factory=PhysicalTensorLayoutPolicy)
    kv_cache: KvCacheExecutionPolicy = field(default_factory=KvCacheExecutionPolicy)
    speculative: SpeculativeExecutionPolicy = field(default_factory=SpeculativeExecutionPolicy)
    quantized_comm: QuantizedCommPolicy = field(default_factory=QuantizedCommPolicy)
    diffusion: DiffusionExecutionPolicy = field(default_factory=DiffusionExecutionPolicy)
    fusions: FusionPassPolicy = field(default_factory=FusionPassPolicy)
    schema_version: Literal["sim.feature_essence/2"] = field(
        init=False, default="sim.feature_essence/2"
    )

    def __post_init__(self) -> None:
        # Pure physical consistency checks ONLY! Framework mutual exclusions (e.g. SP + quantized_allreduce,
        # fused_dispatch_combine + shared_expert overlap) live strictly in outer stacks/<stack>/capability_catalog.py
        # as declarative MutualExclusionRule entries — ZERO vendor MX rules inside L0 core!
        if self.kv_cache.enable_kv_nz and self.tensor_layout.kv_layout != "FRACTAL_NZ":
            raise ValueError("kv_cache.enable_kv_nz=True requires tensor_layout.kv_layout == 'FRACTAL_NZ'")
        if self.speculative.num_speculative_tokens > 0:
            stride = self.speculative.verify_query_tokens
            for bset in self.capture.bucket_sets:
                if bset.units == "verify_slots" and any(b % stride != 0 for b in bset.buckets):
                    raise ValueError(f"verify_slots buckets must be multiples of verify_query_tokens={stride}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture": encode(self.capture),
            "concurrency": encode(self.concurrency),
            "diffusion": encode(self.diffusion),
            "expert_placement": encode(self.expert_placement),
            "fusions": encode(self.fusions),
            "kv_cache": encode(self.kv_cache),
            "microbatch": encode(self.microbatch),
            "quantized_comm": encode(self.quantized_comm),
            "schema_version": encode(self.schema_version),
            "sequence_parallel": encode(self.sequence_parallel),
            "sharding": encode(self.sharding),
            "speculative": encode(self.speculative),
            "tensor_layout": encode(self.tensor_layout),
        }
