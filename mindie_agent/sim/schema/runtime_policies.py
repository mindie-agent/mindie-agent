# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Orthogonal typed stack-context, admission, speculative, and sharding policy contracts.

[Role] Define frozen L0 policy groups for stack context, admission, speculation,
  and sharding overrides consumed by Sim backend engines.
[Invariants] Strictly typed frozen dataclasses; zero ``dict <-> Case`` round-trip logic.
[Timeouts & Locks] Pure metadata records; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.feature_plan import (
    CapturedExecutionMode,
    ForceEplbMode,
    ForceEplbTransportKind,
    KdaParallelAxisKind,
    MmEncoderTpMode,
    RuntimeMambaCacheDtype,
    RuntimeMambaCacheMode,
    RuntimeOptimizationMode,
    SpeculativeDraftMode,
    SpeculativeExecutionPolicy,
    SpScopeKind,
    StageEAdmissionModeKind,
    StageEProvenanceTierKind,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot

from .runtime_evidence import (
    FeatureTrackReportSpec,
    ScopedTpOverride,
)
from .stack_contracts import ManifestBinding, ManifestBindingState, StackTrackSpec

SpeculativeAcceptanceSource = Literal["measured", "explicit"]


def _parse_manifest_binding_state(value: str) -> ManifestBindingState:
    if value == "unmerged_pr":
        return "unmerged_pr"
    return "merged"

@dataclass(frozen=True, slots=True)
class RuntimeStackContext:
    """Typed stack identity, capture mode, profile, and scope context for ``Software``."""

    stack_id: str = ""
    feature_track: str = ""
    stack_track: str = ""
    deployment_role: str = ""
    target_arch: str = ""
    hardware_sku: str = ""
    raw_eager: bool = False
    captured_execution_mode: CapturedExecutionMode = ""
    model_runner_v2: Slot[bool] = EMPTY_SLOT
    va_recommended: bool = False
    va_recommended_explicit: Slot[bool] = EMPTY_SLOT
    va_recommended_mtp_proposal_tokens: int = 0
    va_profile_present: bool = False
    va_profile_sp: Slot[bool] = EMPTY_SLOT
    va_profile_name: str = ""
    va_profile_hardware_arch: str = ""
    optimization_mode: RuntimeOptimizationMode = ""
    scenario_declared: Slot[bool] = EMPTY_SLOT
    language_model_only: bool = False
    legacy_service_regime_diagnostics: bool = False
    feature_track_report: Slot[FeatureTrackReportSpec] = EMPTY_SLOT
    abi_track_spec: Slot[StackTrackSpec] = EMPTY_SLOT
    abi_pr_track: str = ""
    abi_manifest_bindings: tuple[ManifestBinding, ...] = ()

    def resolved_abi_track(self, *, spine_track: str = "") -> str:
        """Resolve the effective ABI PR track from typed stack context fields."""
        if self.abi_track_spec.present and self.abi_track_spec.value.track:
            return self.abi_track_spec.value.track.strip().lower()
        if self.abi_pr_track:
            return self.abi_pr_track.strip().lower()
        if self.raw_eager:
            return "eager"
        if self.feature_track_report.present and self.feature_track_report.value.feature_track:
            return self.feature_track_report.value.feature_track.strip().lower()
        if spine_track:
            return spine_track.strip().lower()
        return "shipping"

    def resolved_abi_bindings(self, *, pr_track: str) -> tuple[ManifestBinding, ...]:
        """Resolve active ABI manifest bindings from typed stack context fields."""
        if self.abi_manifest_bindings:
            return self.abi_manifest_bindings
        if self.abi_track_spec.present and self.abi_track_spec.value.active_bindings:
            return self.abi_track_spec.value.active_bindings
        if pr_track in {"proposed", "target"} and self.feature_track_report.present:
            report = self.feature_track_report.value
            active_ids = {
                entry.mechanism_id.strip()
                for entry in report.active_mechanisms
                if entry.mechanism_id.strip()
            }
            bindings: list[ManifestBinding] = []
            for entry in report.unmerged_pr_mechanisms:
                if entry.mechanism_id and entry.mechanism_id in active_ids:
                    bindings.append(ManifestBinding(
                        mechanism_id=entry.mechanism_id,
                        state=_parse_manifest_binding_state(entry.state),
                        ref=entry.ref if entry.ref else entry.mechanism_id,
                        lowering_pass_id=entry.lowering_pass_id,
                        archs=entry.archs,
                        models=entry.models,
                        options=(),
                        capability_predicates=entry.capability_predicates,
                        phase_scope=entry.phase_scope.value_or(()),
                        notes=entry.notes,
                    ))
            return tuple(bindings)
        return ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_manifest_bindings": encode(self.abi_manifest_bindings),
            "abi_pr_track": encode(self.abi_pr_track),
            "abi_track_spec": encode(self.abi_track_spec),
            "captured_execution_mode": encode(self.captured_execution_mode),
            "deployment_role": encode(self.deployment_role),
            "feature_track": encode(self.feature_track),
            "feature_track_report": encode(self.feature_track_report),
            "hardware_sku": encode(self.hardware_sku),
            "language_model_only": encode(self.language_model_only),
            "legacy_service_regime_diagnostics": encode(self.legacy_service_regime_diagnostics),
            "model_runner_v2": encode(self.model_runner_v2),
            "optimization_mode": encode(self.optimization_mode),
            "raw_eager": encode(self.raw_eager),
            "scenario_declared": encode(self.scenario_declared),
            "stack_id": encode(self.stack_id),
            "stack_track": encode(self.stack_track),
            "target_arch": encode(self.target_arch),
            "va_profile_hardware_arch": encode(self.va_profile_hardware_arch),
            "va_profile_name": encode(self.va_profile_name),
            "va_profile_present": encode(self.va_profile_present),
            "va_profile_sp": encode(self.va_profile_sp),
            "va_recommended": encode(self.va_recommended),
            "va_recommended_explicit": encode(self.va_recommended_explicit),
            "va_recommended_mtp_proposal_tokens": encode(self.va_recommended_mtp_proposal_tokens),
        }


@dataclass(frozen=True, slots=True)
class RuntimeAdmissionPolicy:
    """Typed Stage E admission, provenance tier, and diagnostic flags for ``Software``."""

    stage_e_admission_mode: StageEAdmissionModeKind = ""
    provenance_tier: StageEProvenanceTierKind = ""
    production_prediction: bool = True
    diagnostic_mode: bool = False
    diagnostic_gaps: tuple[str, ...] = ()
    model_checkpoint_fingerprint: str = ""
    effective_quant_class: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "diagnostic_gaps": encode(self.diagnostic_gaps),
            "diagnostic_mode": encode(self.diagnostic_mode),
            "effective_quant_class": encode(self.effective_quant_class),
            "model_checkpoint_fingerprint": encode(self.model_checkpoint_fingerprint),
            "production_prediction": encode(self.production_prediction),
            "provenance_tier": encode(self.provenance_tier),
            "stage_e_admission_mode": encode(self.stage_e_admission_mode),
        }


@dataclass(frozen=True, slots=True)
class DsparkSlotOverrides:
    """Typed DSpark draft override geometry attached to ``RuntimeSpeculativeInput``."""

    num_speculative_tokens: int = 0
    mtp_layers: int = 0
    context_window: int = 0
    context_stride: int = 0
    max_num_seqs: int = 0
    draft_layers: int = 0
    draft_hidden_size: int = 0
    draft_num_heads: int = 0
    draft_num_kv_heads: int = 0
    draft_head_dim: int = 0
    draft_intermediate_size: int = 0
    draft_moe_intermediate_size: int = 0
    draft_num_experts: int = 0
    draft_top_k: int = 0
    draft_num_shared_experts: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "context_stride": encode(self.context_stride),
            "context_window": encode(self.context_window),
            "draft_head_dim": encode(self.draft_head_dim),
            "draft_hidden_size": encode(self.draft_hidden_size),
            "draft_intermediate_size": encode(self.draft_intermediate_size),
            "draft_layers": encode(self.draft_layers),
            "draft_moe_intermediate_size": encode(self.draft_moe_intermediate_size),
            "draft_num_experts": encode(self.draft_num_experts),
            "draft_num_heads": encode(self.draft_num_heads),
            "draft_num_kv_heads": encode(self.draft_num_kv_heads),
            "draft_num_shared_experts": encode(self.draft_num_shared_experts),
            "draft_top_k": encode(self.draft_top_k),
            "max_num_seqs": encode(self.max_num_seqs),
            "mtp_layers": encode(self.mtp_layers),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
        }


@dataclass(frozen=True, slots=True)
class RuntimeSpeculativeContractSpec:
    """Closed typed speculative execution contract mirror attached to ``RuntimeSpeculativeInput``."""

    archetype: str = ""
    spec_method: str = ""
    num_speculative_tokens: int = 0
    requires_draft_spec: bool = False
    draft_kv_dtype: str = ""
    draft_tp: int = 0
    draft_pp: int = 0
    draft_dcp: int = 0
    draft_ep_enabled: bool = False
    draft_eplb_enabled: bool = False
    neural_draft_forwards: int = 0
    requires_draft_prepare: bool = False
    sample_from_anchor: bool = False
    hc_collapse_before_sp_gather: bool = False
    connector_kind: str = ""
    layout_kind: str = ""
    optimization_mode: RuntimeOptimizationMode = ""
    allow_synthetic_gqa: bool = False
    draft_provenance: str = ""
    acceptance_rate: Slot[float] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "acceptance_rate": encode(self.acceptance_rate),
            "allow_synthetic_gqa": encode(self.allow_synthetic_gqa),
            "archetype": encode(self.archetype),
            "connector_kind": encode(self.connector_kind),
            "draft_dcp": encode(self.draft_dcp),
            "draft_ep_enabled": encode(self.draft_ep_enabled),
            "draft_eplb_enabled": encode(self.draft_eplb_enabled),
            "draft_kv_dtype": encode(self.draft_kv_dtype),
            "draft_pp": encode(self.draft_pp),
            "draft_provenance": encode(self.draft_provenance),
            "draft_tp": encode(self.draft_tp),
            "hc_collapse_before_sp_gather": encode(self.hc_collapse_before_sp_gather),
            "layout_kind": encode(self.layout_kind),
            "neural_draft_forwards": encode(self.neural_draft_forwards),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "optimization_mode": encode(self.optimization_mode),
            "requires_draft_prepare": encode(self.requires_draft_prepare),
            "requires_draft_spec": encode(self.requires_draft_spec),
            "sample_from_anchor": encode(self.sample_from_anchor),
            "spec_method": encode(self.spec_method),
        }


@dataclass(frozen=True, slots=True)
class RuntimeSpeculativeAcceptanceSpec:
    """Closed slotted acceptance spec hydrated from ``metadata['speculative']``."""

    draft_len: int = 0
    acceptance: Slot[tuple[float, ...]] = EMPTY_SLOT
    acceptance_mode: Literal["marginal", "conditional"] = "marginal"
    accepted_distribution: Slot[tuple[float, ...]] = EMPTY_SLOT
    source: str = ""
    label: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "acceptance": encode(self.acceptance),
            "acceptance_mode": encode(self.acceptance_mode),
            "accepted_distribution": encode(self.accepted_distribution),
            "draft_len": encode(self.draft_len),
            "label": encode(self.label),
            "source": encode(self.source),
        }


@dataclass(frozen=True, slots=True)
class RuntimeSpeculativeInput:
    """Typed speculative decoding inputs and draft overrides for ``Software``."""

    spec_method: str = ""
    draft_mode: SpeculativeDraftMode = ""
    num_speculative_tokens: int = 0
    num_speculative_tokens_declared: bool = False
    draft_proposal_tokens: int | tuple[int, ...] = 0
    draft_proposal_tokens_declared: bool = False
    draft_accept_tokens: Slot[float] = EMPTY_SLOT
    speculative_draft_tensor_parallel_size: int = 0
    draft_max_model_len: int = 0
    draft_enforce_eager: Slot[bool] = EMPTY_SLOT
    allow_synthetic_gqa_draft: bool = False
    draft_capture_bucket: Slot[int] = EMPTY_SLOT
    multi_module_mtp_n_predict: int = 0
    num_speculative_state_blocks: Slot[int] = EMPTY_SLOT
    num_prefill_checkpoint_blocks: int = 0
    mamba_cache_mode: RuntimeMambaCacheMode = ""
    mamba_cache_dtype: RuntimeMambaCacheDtype = ""
    mamba_ssm_cache_dtype: RuntimeMambaCacheDtype = ""
    record_stride: Slot[int] = EMPTY_SLOT
    speculative_kv_dtype: str = ""
    draft_model_name: str = ""
    draft_model_key: str = ""
    draft_quantization: str = ""
    draft_sample_method: str = ""
    draft_activation_dtype: str = ""
    draft_weight_dtype: str = ""
    latent_moe_dspark_c8_mla: bool = False
    mtp_propose_kv_dtype: str = ""
    mtp_draft_decode_mode: str = ""
    wy_cube_speculative_verify: bool = False
    async_recover_ssm_commit: bool = False
    recover_ssm_readiness: str = ""
    dspark_overrides: Slot[DsparkSlotOverrides] = EMPTY_SLOT
    speculative_contract: Slot[RuntimeSpeculativeContractSpec] = EMPTY_SLOT
    speculative_spec: Slot[RuntimeSpeculativeAcceptanceSpec] = EMPTY_SLOT
    speculative_policy: Slot[SpeculativeExecutionPolicy] = EMPTY_SLOT

    @property
    def draft_proposal_count(self) -> int:
        if isinstance(self.draft_proposal_tokens, int):
            return self.draft_proposal_tokens
        return max(self.draft_proposal_tokens, default=0)

    @property
    def declared_proposal_tokens(self) -> Slot[int]:
        """Distinguish explicit ``0`` proposal width from undeclared fallback."""
        has_draft_prop = (
            self.draft_proposal_tokens_declared
            or (isinstance(self.draft_proposal_tokens, int) and self.draft_proposal_tokens != 0)
            or (isinstance(self.draft_proposal_tokens, tuple) and bool(self.draft_proposal_tokens))
        )
        if has_draft_prop:
            return Slot.of(self.draft_proposal_count)
        if self.num_speculative_tokens_declared or self.num_speculative_tokens != 0:
            return Slot.of(self.num_speculative_tokens)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allow_synthetic_gqa_draft": encode(self.allow_synthetic_gqa_draft),
            "async_recover_ssm_commit": encode(self.async_recover_ssm_commit),
            "draft_accept_tokens": encode(self.draft_accept_tokens),
            "draft_activation_dtype": encode(self.draft_activation_dtype),
            "draft_capture_bucket": encode(self.draft_capture_bucket),
            "draft_enforce_eager": encode(self.draft_enforce_eager),
            "draft_max_model_len": encode(self.draft_max_model_len),
            "draft_mode": encode(self.draft_mode),
            "draft_model_key": encode(self.draft_model_key),
            "draft_model_name": encode(self.draft_model_name),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "draft_proposal_tokens_declared": encode(self.draft_proposal_tokens_declared),
            "draft_quantization": encode(self.draft_quantization),
            "draft_sample_method": encode(self.draft_sample_method),
            "draft_weight_dtype": encode(self.draft_weight_dtype),
            "dspark_overrides": encode(self.dspark_overrides),
            "latent_moe_dspark_c8_mla": encode(self.latent_moe_dspark_c8_mla),
            "mamba_cache_dtype": encode(self.mamba_cache_dtype),
            "mamba_cache_mode": encode(self.mamba_cache_mode),
            "mamba_ssm_cache_dtype": encode(self.mamba_ssm_cache_dtype),
            "mtp_draft_decode_mode": encode(self.mtp_draft_decode_mode),
            "mtp_propose_kv_dtype": encode(self.mtp_propose_kv_dtype),
            "multi_module_mtp_n_predict": encode(self.multi_module_mtp_n_predict),
            "num_prefill_checkpoint_blocks": encode(self.num_prefill_checkpoint_blocks),
            "num_speculative_state_blocks": encode(self.num_speculative_state_blocks),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "num_speculative_tokens_declared": encode(self.num_speculative_tokens_declared),
            "record_stride": encode(self.record_stride),
            "recover_ssm_readiness": encode(self.recover_ssm_readiness),
            "spec_method": encode(self.spec_method),
            "speculative_contract": encode(self.speculative_contract),
            "speculative_draft_tensor_parallel_size": encode(self.speculative_draft_tensor_parallel_size),
            "speculative_kv_dtype": encode(self.speculative_kv_dtype),
            "speculative_policy": encode(self.speculative_policy),
            "speculative_spec": encode(self.speculative_spec),
            "wy_cube_speculative_verify": encode(self.wy_cube_speculative_verify),
        }


@dataclass(frozen=True, slots=True)
class QuantizedAllReduceOverride:
    """Typed quantized all-reduce collective configuration."""

    enabled: bool = False
    dtype: str = ""
    scope: str = ""
    min_numel: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "enabled": encode(self.enabled),
            "min_numel": encode(self.min_numel),
            "scope": encode(self.scope),
        }


@dataclass(frozen=True, slots=True)
class ShippingCollectivePolicy:
    """Typed shipping collective algorithm policy projected from stack lowering."""

    allreduce_algo: str = ""
    allgather_algo: str = ""
    reduce_scatter_algo: str = ""
    alltoall_algo: str = ""
    alltoallv_algo: str = ""
    transport: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allgather_algo": encode(self.allgather_algo),
            "allreduce_algo": encode(self.allreduce_algo),
            "alltoall_algo": encode(self.alltoall_algo),
            "alltoallv_algo": encode(self.alltoallv_algo),
            "reduce_scatter_algo": encode(self.reduce_scatter_algo),
            "transport": encode(self.transport),
        }


@dataclass(frozen=True, slots=True)
class RuntimeShardingOverrides:
    """Typed fine-grained TP, sequence-parallel, CP, EPLB, and collective overrides."""

    o_proj_tp_size: int = 0
    mlp_tp_size: int = 0
    lmhead_tp_size: int = 0
    embed_tp_size: int = 0
    scoped_tp_config: Slot[ScopedTpOverride] = EMPTY_SLOT
    draft_tp_overrides: Slot[ScopedTpOverride] = EMPTY_SLOT
    enable_flashcomm1: bool = False
    sp_enabled: Slot[bool] = EMPTY_SLOT
    sp_scope: SpScopeKind = ""
    force_eplb_mode: ForceEplbMode = "off"
    force_eplb_transport: ForceEplbTransportKind = ""
    enable_ep_alltoall: bool = False
    ep_ranks_per_node: int = 0
    engram_dp_shared_memory: bool = False
    kda_parallel_axis: KdaParallelAxisKind = ""
    kda_pcp_head_sharding: Slot[bool] = EMPTY_SLOT
    all2all_backend: str = ""
    moe_comm_mode: str = ""
    moe_dynamic_comm_enabled: Slot[bool] = EMPTY_SLOT
    moe_dynamic_default_max_seqs: int = 0
    quantized_allreduce: Slot[QuantizedAllReduceOverride] = EMPTY_SLOT
    shipping_collective_policy: Slot[ShippingCollectivePolicy] = EMPTY_SLOT
    enable_shared_expert_dp: bool = False
    enable_multistream_moe: bool = False
    multistream_overlap_gate: bool = False
    cp_kv_cache_interleave_size: int = 0
    enable_sfa_dcp_sharded_indexer: Slot[bool] = EMPTY_SLOT
    dcp_q_replicate: bool = False
    universal_dcp_query_gather: Slot[bool] = EMPTY_SLOT
    mm_encoder_tp_mode: MmEncoderTpMode = ""
    enable_pcp_o_proj_weight_sharding: bool = False
    dcp_sparse_imbalance: Slot[float] = EMPTY_SLOT
    pcp_w8a8_quantized_allgather: bool = False
    sfa_dcp_force_tmajor_restore: bool = False
    moe_dispatch_quantization: str = ""
    eplb_peak_to_avg: Slot[float] = EMPTY_SLOT
    ep_overlap_ratio: Slot[float] = EMPTY_SLOT
    enable_group_send: Slot[bool] = EMPTY_SLOT
    shared_expert_layout: str = ""
    shared_expert_parallel_mode: str = ""
    moe_grouped_gemm_rows: Slot[int | str] = EMPTY_SLOT
    moe_mega_moe_supported: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "all2all_backend": encode(self.all2all_backend),
            "cp_kv_cache_interleave_size": encode(self.cp_kv_cache_interleave_size),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "dcp_sparse_imbalance": encode(self.dcp_sparse_imbalance),
            "draft_tp_overrides": encode(self.draft_tp_overrides),
            "embed_tp_size": encode(self.embed_tp_size),
            "enable_ep_alltoall": encode(self.enable_ep_alltoall),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "enable_group_send": encode(self.enable_group_send),
            "enable_multistream_moe": encode(self.enable_multistream_moe),
            "enable_pcp_o_proj_weight_sharding": encode(self.enable_pcp_o_proj_weight_sharding),
            "enable_sfa_dcp_sharded_indexer": encode(self.enable_sfa_dcp_sharded_indexer),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "engram_dp_shared_memory": encode(self.engram_dp_shared_memory),
            "ep_overlap_ratio": encode(self.ep_overlap_ratio),
            "ep_ranks_per_node": encode(self.ep_ranks_per_node),
            "eplb_peak_to_avg": encode(self.eplb_peak_to_avg),
            "force_eplb_mode": encode(self.force_eplb_mode),
            "force_eplb_transport": encode(self.force_eplb_transport),
            "kda_parallel_axis": encode(self.kda_parallel_axis),
            "kda_pcp_head_sharding": encode(self.kda_pcp_head_sharding),
            "lmhead_tp_size": encode(self.lmhead_tp_size),
            "mlp_tp_size": encode(self.mlp_tp_size),
            "mm_encoder_tp_mode": encode(self.mm_encoder_tp_mode),
            "moe_comm_mode": encode(self.moe_comm_mode),
            "moe_dispatch_quantization": encode(self.moe_dispatch_quantization),
            "moe_dynamic_comm_enabled": encode(self.moe_dynamic_comm_enabled),
            "moe_dynamic_default_max_seqs": encode(self.moe_dynamic_default_max_seqs),
            "moe_grouped_gemm_rows": encode(self.moe_grouped_gemm_rows),
            "moe_mega_moe_supported": encode(self.moe_mega_moe_supported),
            "multistream_overlap_gate": encode(self.multistream_overlap_gate),
            "o_proj_tp_size": encode(self.o_proj_tp_size),
            "pcp_w8a8_quantized_allgather": encode(self.pcp_w8a8_quantized_allgather),
            "quantized_allreduce": encode(self.quantized_allreduce),
            "scoped_tp_config": encode(self.scoped_tp_config),
            "sfa_dcp_force_tmajor_restore": encode(self.sfa_dcp_force_tmajor_restore),
            "shared_expert_layout": encode(self.shared_expert_layout),
            "shared_expert_parallel_mode": encode(self.shared_expert_parallel_mode),
            "shipping_collective_policy": encode(self.shipping_collective_policy),
            "sp_enabled": encode(self.sp_enabled),
            "sp_scope": encode(self.sp_scope),
            "universal_dcp_query_gather": encode(self.universal_dcp_query_gather),
        }
