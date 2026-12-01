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

from dataclasses import dataclass, field
from typing import Literal

from .bindings import OccurrenceKey, cached_canonical_sha256
from .leaf_linkage import SpeculativeMethod
from .memory_ledger import OffloadPolicySpec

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
DeploymentRole = Literal["colocated", "pd_prefill", "pd_decode"]
StepPhase = Literal["prefill", "decode", "mixed", "denoise"]
CaptureModeV5 = Literal[
    "NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"
]
MhcBoundaryMode = Literal["none", "pr", "ideal"]
EplbMode = Literal["off", "dynamic", "static"]
ForceEplbMode = Literal["off", "sp_mc2", "mc2_tp"]
MoeCommPolicy = Literal["auto", "allgather", "alltoall", "alltoallv", "mc2", "dynamic", "deepep"]
QuantAllReduceDtype = Literal["none", "int8", "mxfp8"]
MambaCacheMode = Literal["none", "align"]
ConnectorKind = Literal[
    "none",
    "mooncake_v1",
    "mooncake_v2",
    "mooncake_push",
    "mooncake_hybrid",
    "mooncake_d2rh",
    "ascend_store",
    "hisparse",
    "preempt_offload",
    "npu_offload",
]
CanonicalPassId = Literal[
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


# ---------------------------------------------------------------------------
# Seven Typed Per-Domain Feature Sub-Configs (ZERO untyped dict escape hatches)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphCaptureFeatureConfig:
    """Lossless 5-mode ACLGraph / torch.compile / NPUGraphEx configuration (closes FF-07 / PURE-011)."""

    capture_mode: CaptureModeV5 = "NONE"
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
        if self.raw_eager_baseline and (self.capture_mode != "NONE" or self.enable_torch_compile):
            raise ValueError("raw_eager_forbids_graph_capture_or_compile")
        if self.breakable_cudagraph and self.enable_npugraph_ex:
            raise ValueError("breakable_cudagraph_forbids_npugraph_ex")

    def step_uses_graph_replay(self, phase: StepPhase) -> bool:
        """Exact step-level capture eligibility (closes R3-07 trace_receipt misclassification)."""
        if self.capture_mode == "NONE":
            return False
        if self.capture_mode == "FULL_DECODE_ONLY":
            return phase == "decode"
        return self.capture_mode in {"FULL", "FULL_AND_PIECEWISE", "PIECEWISE"}


@dataclass(frozen=True, slots=True)
class FineGrainedTpConfig:
    """Upstream vllm-ascend finegrained_tp_config (closes FF-21 inverted local_projection_tp)."""

    oproj_tp: int = 1
    mlp_tp: int = 1
    lmhead_tp: int = 1
    embedding_tp: int = 1
    shared_expert_tp: int = 1
    qkv_iproj_tp: int = 1
    gproj_tp: int = 1

    @property
    def any_active(self) -> bool:
        return any(
            v > 1
            for v in (
                self.oproj_tp,
                self.mlp_tp,
                self.lmhead_tp,
                self.embedding_tp,
                self.shared_expert_tp,
                self.qkv_iproj_tp,
                self.gproj_tp,
            )
        )


@dataclass(frozen=True, slots=True)
class ParallelShardingFeatureConfig:
    """Single source for SP/FlashComm1, Fine-Grained TP, PCP/DCP & Quantized AllReduce (closes FF-11/20/21, PURE-003)."""

    sp_enabled: bool = False  # FlashComm1 / sequence_parallel
    finegrained_tp: FineGrainedTpConfig = field(default_factory=FineGrainedTpConfig)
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

    def __post_init__(self) -> None:
        # Upstream vllm-ascend@0744daa ascend_config.py:874-885 hard mutex!
        if self.sp_enabled and self.quantized_allreduce_dtype != "none":
            raise ValueError("sp_mutually_exclusive_with_quantized_allreduce")


@dataclass(frozen=True, slots=True)
class MoeRoutingFeatureConfig:
    """Single source for MC2, MegaMoE, MSO, EPLB, Force-EPLB & DeepEP (closes FF-04/19/24, PURE-010)."""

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
    deepep_enabled: bool = False
    deepep_ranks_per_node: int = 0

    def __post_init__(self) -> None:
        # Upstream vllm-ascend@0744daa ascend_config.py:923-928,1106 hard mutexes!
        if self.enable_fused_mc2 != 0 and self.multistream_overlap_shared_expert:
            raise ValueError("enable_fused_mc2_mutually_exclusive_with_mso_shared_expert")
        if self.enable_fused_mc2 != 0 and self.mc2_comm_alg == "hierarchy":
            raise ValueError("enable_fused_mc2_mutually_exclusive_with_hierarchy_mc2")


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
    enabled_passes: tuple[CanonicalPassId, ...] = ()


@dataclass(frozen=True, slots=True)
class SpeculativeRecurrentFeatureConfig:
    """Single source for speculative decoding, RecoverSSM, WY-Cube & Mamba/GDN cache alignment (closes FF-06/22/28)."""

    method: SpeculativeMethod = "none"
    num_speculative_tokens: int = 0
    draft_tp: int = 1
    draft_max_model_len: int = 0
    draft_enforce_eager: bool = False
    recover_ssm_enabled: bool = False
    async_recover_ssm_commit: bool = False
    wy_cube_speculative_verify: bool = False
    mamba_cache_mode: MambaCacheMode = "none"
    mamba_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    gdn_internal_prefill_checkpoints: bool = False
    latent_moe_dspark_c8_mla: bool = False
    mrv2_enabled: bool = True
    ngram_history_window: int = 0
    prompt_lookup_min: int = 0
    prompt_lookup_max: int = 0
    use_eagle_block_drop: bool = False
    num_hash_lookahead_tokens: int = 0

    def __post_init__(self) -> None:
        # Upstream vllm-ascend@0744daa RecoverSSM & FF-28 WY-Cube invariants!
        if self.recover_ssm_enabled and self.num_speculative_tokens <= 0:
            raise ValueError("recover_ssm_requires_speculative_tokens_gt_0")
        if self.wy_cube_speculative_verify and not self.recover_ssm_enabled:
            raise ValueError("wy_cube_speculative_verify_requires_recover_ssm_enabled")


@dataclass(frozen=True, slots=True)
class ServingAndOffloadFeatureConfig:
    """Unified serving, prefix cache, PD transfer, offload & weight layout controls (closes FF-13/22/27)."""

    enable_chunked_prefill: bool = True
    # Single truth replacing split `prefix_cache_mode` vs `enable_prefix_caching` (FF-22)!
    enable_prefix_caching: bool = False
    async_scheduling: bool = False
    enable_dbo: bool = False  # Rejected fail-closed on vllm-ascend@0744daa
    use_ubatching: bool = False
    sparse_kv_offload: bool = False
    kv_transfer_connector: ConnectorKind = "none"
    enable_kv_nz: bool = False
    weight_nz_mode: Literal[0, 1] = 1
    recompute_scheduler_enable: bool = False
    offload_policy: OffloadPolicySpec = field(default_factory=OffloadPolicySpec)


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
    diffusion: DiffusionFeatureConfig | None = None
    resolved_abi_pins: tuple[tuple[str, str], ...] = ()
    schema_version: Literal["sim.feature_plan/1"] = field(init=False, default="sim.feature_plan/1")
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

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
    unmatched_reason: str | None = None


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
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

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
