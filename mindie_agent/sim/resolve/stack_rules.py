# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite declarative L2 stack capability, trait-mapping, provider, and admission tables.

[Role] Express version/ABI capabilities across all 5 runtime stacks
  (``vllm_ascend`` RC1 vs Nightly, ``qwen4_a5``, ``diffusion_native``,
  ``ideal_target``, ``raw_eager``), orthogonal structural trait -> implementation
  mappings across all 9 LLM families + diffusion, optional provider requirements,
  and admission constraints as pure frozen tables with open-source ``source_ref``
  provenance.
[Invariants] Strictly finite declarative tables: zero DSL, zero dynamic
  expressions, zero callbacks, zero priority override chains, and zero
  model-name branching (AG014).
[Timeouts & Locks] Pure frozen table lookups; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.types import FeatureTrackKind, GraphCaptureMode, HcclExpansionMode

from . import modes
from .contracts import (
    AttentionMechanismPolicy,
    CaptureMechanismPolicy,
    LinearMechanismPolicy,
    MlaMechanismPolicy,
    MoeMechanismPolicy,
    QuantCachePolicy,
    SpeculationMechanismPolicy,
    SpNormMechanismPolicy,
    StackPolicyDelta,
    diff_attention_policies,
    diff_mla_policies,
    diff_moe_policies,
    diff_remaining_policies,
    impl_resolve_spec_recover_ssm,
    impl_select_capture_bucket,
    impl_select_draft_mc2_a2,
    impl_select_draft_mc2_a3_a5,
    impl_select_draft_mc2_disabled,
    impl_select_gdn_prefill_a3,
    impl_select_gdn_prefill_a5,
    impl_select_gdn_prefill_packed,
    impl_select_mixed_phase_fia_split,
    impl_select_mla_prolog_a3,
    impl_select_mla_prolog_a5,
    impl_select_mla_prolog_disabled,
    impl_select_moe_comm_a2,
    impl_select_moe_comm_a3,
    impl_select_moe_comm_a5,
    impl_select_qkv_norm_rope_mode,
    impl_select_shared_swiglu_allow_all,
    impl_select_shared_swiglu_nightly,
    impl_select_shared_swiglu_rc1,
    impl_select_unit_offset_a2_a3,
    impl_select_unit_offset_a5,
)
from .stack_rules_matrix import (
    COMM_CAPABILITY_RULES as COMM_CAPABILITY_RULES,
)
from .stack_rules_matrix import (
    QUANT_CAPABILITY_RULES as QUANT_CAPABILITY_RULES,
)
from .stack_rules_matrix import (
    STACK_RELEASE_MANIFESTS as STACK_RELEASE_MANIFESTS,
)
from .stack_rules_matrix import (
    STRUCTURAL_FAMILY_CAPABILITY_RULES as STRUCTURAL_FAMILY_CAPABILITY_RULES,
)
from .stack_rules_matrix import (
    TRAIT_IMPLEMENTATION_RULES as TRAIT_IMPLEMENTATION_RULES,
)
from .stack_rules_matrix import (
    ApplicabilityDomain as ApplicabilityDomain,
)
from .stack_rules_matrix import (
    ArchFamilyId as ArchFamilyId,
)
from .stack_rules_matrix import (
    CommCapabilityRule as CommCapabilityRule,
)
from .stack_rules_matrix import (
    ConstraintKind as ConstraintKind,
)
from .stack_rules_matrix import (
    ConstraintSeverity as ConstraintSeverity,
)
from .stack_rules_matrix import (
    PolicyMechanismKind as PolicyMechanismKind,
)
from .stack_rules_matrix import (
    QuantCapabilityRule as QuantCapabilityRule,
)
from .stack_rules_matrix import (
    RuleMinTrack as RuleMinTrack,
)
from .stack_rules_matrix import (
    SourceBlobAnchor as SourceBlobAnchor,
)
from .stack_rules_matrix import (
    StackDomainId as StackDomainId,
)
from .stack_rules_matrix import (
    StackFrameworkId as StackFrameworkId,
)
from .stack_rules_matrix import (
    StackPolicyKey as StackPolicyKey,
)
from .stack_rules_matrix import (
    StackReleaseId as StackReleaseId,
)
from .stack_rules_matrix import (
    StackReleaseManifest as StackReleaseManifest,
)
from .stack_rules_matrix import (
    StackTrackId as StackTrackId,
)
from .stack_rules_matrix import (
    StructuralFamilyCapabilityRule as StructuralFamilyCapabilityRule,
)
from .stack_rules_matrix import (
    TraitImplementationRule as TraitImplementationRule,
)
from .stack_rules_matrix import (
    TraitKind as TraitKind,
)

DEFAULT_STACK_ID: Final[str] = "vllm_ascend"
DEFAULT_STACK_PIN: Final[str] = "rc1"
DEFAULT_KV_BLOCK_SIZE: Final[int] = 128
DEFAULT_INDEX_KERNEL_BLOCK_SIZE: Final[int] = 128
SUPPORTED_INDEX_KERNEL_BLOCK_SIZES: Final[tuple[int, ...]] = (16, 32, 64, 128)
INDEX_KERNEL_BLOCK_ALIGN: Final[int] = 16
INDEX_KERNEL_BLOCK_MAX: Final[int] = 128
PAIRED_SFA_MIN_MANAGER_BLOCK: Final[int] = 256

# RC1 / nightly / Qwen4 HCCL group initialization sets buffer sizes and
# names only. On A5 the default AICPU_TS has the canonical mode AI_CPU.
# device/device_op.py selects CCU for MM+RS only on explicit CCU_SCHED.
_A5_HCCL: Final[tuple[tuple[ArchFamilyId, HcclExpansionMode], ...]] = (("A5", "AI_CPU"),)
_VLLM_HCCL: Final[tuple[tuple[ArchFamilyId, HcclExpansionMode], ...]] = (
    ("A2", "AIV"), ("A3", "AIV"), *_A5_HCCL,
)

_ALL_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A2", "A3", "A5"})
_A3_A5_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A3", "A5"})
_A5_ONLY_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A5"})
_LLM_DOMAINS: Final[frozenset[StackDomainId]] = frozenset({"llm", "vlm"})
_ALL_DOMAINS: Final[frozenset[StackDomainId]] = frozenset({"llm", "vlm", "diffusion"})
_DIFFUSION_ONLY_DOMAINS: Final[frozenset[StackDomainId]] = frozenset({"diffusion"})
_NIGHTLY_TOKENS: Final[frozenset[str]] = frozenset({"nightly", "main", "dev", "head", "next", "0744daac"})


_VLLM_ASCEND_NIGHTLY_REVISION = "a28bbccfd85bd09d749ba6ce3a644a9f6b14a022"
_VLLM_ASCEND_RC1_REVISION = "f76408ca5744871adfe43a15a31a458d973b45fd"


@dataclass(frozen=True, slots=True)
class StackProfileRule:
    """Declarative capability profile for one pinned runtime stack release track."""

    stack_id: str
    track: StackTrackId
    min_cann_version: str
    supported_arch_families: frozenset[ArchFamilyId]
    default_graph_capture: GraphCaptureMode
    default_block_size: int
    default_index_kernel_block_size: int
    supports_megamoe_shared_fusion: bool
    supports_npugraph_ex: bool
    supports_sfa_dcp_sharded_indexer: bool
    supports_multistream_shared_expert: bool
    supports_gdn_mtp_recover_ssm: bool
    supports_mlapo: bool
    default_hccl_mode_by_arch: tuple[tuple[ArchFamilyId, HcclExpansionMode], ...]
    source_ref: str
    supported_domains: frozenset[StackDomainId] = _LLM_DOMAINS
    default_feature_track: FeatureTrackKind = "shipping"
    allows_graph_capture: bool = True
    allows_optional_fusions: bool = True
    supports_kv_trace: bool = False
    supports_super_kernel: bool = False
    supports_paired_sfa_qkv_iproj_tp: bool = False
    unprefixed_recurrent_embedding: bool = False
    supports_sparse_kv_offload: bool = True
    supports_force_eplb: bool = True
    allowed_rewrite_tracks: tuple[str, ...] = ("config",)
    allowed_rewrite_classes: frozenset[str] = frozenset({"shipping"})

    @property
    def sparse_flash_mla_kernel(self) -> Literal["SparseFlashMla", "SparseFlashMlaVllm"]:
        """Only the pinned vLLM nightly adaptor renames the base device kernel."""
        return "SparseFlashMlaVllm" if self == VLLM_ASCEND_NIGHTLY_PROFILE else "SparseFlashMla"

    def _ascend_caller(
        self, name: str, symbol: str, path: str, *, nightly: str, rc1: str,
    ) -> DeclarationSource:
        if self == VLLM_ASCEND_RC1_PROFILE:
            revision, digest = _VLLM_ASCEND_RC1_REVISION, rc1
        elif self == VLLM_ASCEND_NIGHTLY_PROFILE:
            revision, digest = _VLLM_ASCEND_NIGHTLY_REVISION, nightly
        else:
            raise invalid_value_error("env.stack_track", self.track, reason=f"{name} source is unavailable.",
                                      suggested_fix="Select a pinned vLLM-Ascend stack.")
        pin = SourceRef("vllm-project/vllm-ascend", revision, path, digest)
        return replace(pin.to_declaration(name), symbol=symbol)

    @property
    def kda_commit_source(self) -> DeclarationSource:
        """The replay kernel reads FP32 corrections on both architectures and pins."""
        digest = "2a58d61972f1be1affcc0bf30495a3fb8c4a008c0b871fc153ef775d2f6b65f4"
        return self._ascend_caller(
            "kda_recoverssm_commit", "_commit_kda_state_kernel", "vllm_ascend/ops/triton/kda/recoverssm.py",
            nightly=digest, rc1=digest,
        )

    @property
    def packed_indexer_source(self) -> DeclarationSource:
        """The device adaptor calls the same packed-page epilogue at both source pins."""
        return self._ascend_caller(
            "IndexerCompressEpilogV2", "_C_ascend.indexer_compress_epilog_v2", "vllm_ascend/device/device_op.py",
            nightly="434ebe008488bf93b4e2859de99a10982b33dbbce603fe09e1890ccac9efe8c0",
            rc1="3040a3232d61fad50efbfee040063ed4c1ee1556c8de6b47af657ef27c40dda6",
        )

    @property
    def candidate_indexer_source(self) -> DeclarationSource:
        """Both pins dispatch the optional block inputs through QuantLightningIndexerCandidate."""
        digest = "abe2c9a7c189663877396c2268fccb82fe4e107508ecc2e65f6c79dfca26aa1f"
        return self._ascend_caller(
            "VllmAscendQuantLightningIndexerV2", "aclnnVllmAscendQuantLightningIndexerV2",
            "csrc/attention/quant_lightning_indexer_v2/quant_lightning_indexer_v2_torch_adpt.h",
            nightly=digest, rc1=digest,
        )

    def auxiliary_concat_source(self, *, sequence_parallel: bool) -> DeclarationSource:
        """The SP exit packs the hidden state too. Draft features contain only the captures."""
        if sequence_parallel:
            digest = "c2727449717fce046bbd94ea82173216503fb36fad7eb84d850f04139e328dfd"
            return self._ascend_caller(
                "ConcatD", "torch.cat", "vllm_ascend/models/kimi_k3/kimi_k3.py", nightly=digest, rc1=digest,
            )
        return self._ascend_caller(
            "ConcatD", "torch.cat", "vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/dspark_context.py",
            nightly="78ef05269dee2daf2107428e5f7dcb839d8ea0db67306a277d98ba6a6a7a452f",
            rc1="395b69e73238740acabba6c4c539a650350cfa6dc2d40e82c9a70a37ccd4e935",
        )

    def default_hccl_mode(self, arch: ArchFamilyId) -> HcclExpansionMode:
        for arch_key, mode in self.default_hccl_mode_by_arch:
            if arch_key == arch:
                return mode
        raise invalid_value_error(
            "hardware.sku", arch, reason=f"Stack {self.stack_id!r} has no HCCL mode for {arch}.",
            suggested_fix=f"Choose a registered architecture from {sorted(self.supported_arch_families)}.",
            code="SIM_RESOLVE_HCCL_MODE_UNSUPPORTED",
        )


@dataclass(frozen=True, slots=True)
class ProviderCapabilityRule:
    """Declarative optional CANN/Ascend operator provider requirement."""

    provider_id: str
    feature_id: str
    arch_families: frozenset[ArchFamilyId]
    min_cann_version: str
    required_for_shipping: bool
    source_ref: str


@dataclass(frozen=True, slots=True)
class AdmissionConstraintRule:
    """Declarative static admission or downgrade constraint with open-source provenance."""

    rule_id: str
    constraint_kind: ConstraintKind
    description: str
    severity: ConstraintSeverity
    source_ref: str


VLLM_ASCEND_LEGACY_RC1_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id=DEFAULT_STACK_ID,
    track="rc1",
    min_cann_version="9.2.1",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="full_decode_only",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=False,
    supports_npugraph_ex=False,
    supports_sfa_dcp_sharded_indexer=False,
    supports_multistream_shared_expert=True,
    supports_gdn_mtp_recover_ssm=True,
    supports_mlapo=True,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/ascend_config.py",
    supported_domains=_LLM_DOMAINS,
    default_feature_track="shipping",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=False,
    supports_super_kernel=False,
    supports_paired_sfa_qkv_iproj_tp=True,
    unprefixed_recurrent_embedding=True,
    supports_sparse_kv_offload=True,
    supports_force_eplb=True,
)

# f76408ca: ascend_config.py:152-169 gates the two switches on
# HardwareCapability.NPUGRAPH_EX. A2, A3 and A5 all advertise it in
# device/hardware_profile.py:381-412,440,468,521-560.
VLLM_ASCEND_RC1_PROFILE: Final[StackProfileRule] = replace(
    VLLM_ASCEND_LEGACY_RC1_PROFILE,
    default_hccl_mode_by_arch=_VLLM_HCCL,
    supports_npugraph_ex=True,
    supports_super_kernel=True,
    source_ref=STACK_RELEASE_MANIFESTS[("vllm_ascend", "rc1")].source_ref,
)

VLLM_ASCEND_NIGHTLY_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id=DEFAULT_STACK_ID,
    track="nightly",
    min_cann_version="9.3.0",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="full_decode_only",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=True,
    supports_npugraph_ex=True,
    supports_sfa_dcp_sharded_indexer=True,
    supports_multistream_shared_expert=True,
    supports_gdn_mtp_recover_ssm=True,
    supports_mlapo=True,
    default_hccl_mode_by_arch=_VLLM_HCCL,
    source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    supported_domains=_LLM_DOMAINS,
    default_feature_track="shipping",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=True,
    supports_super_kernel=True,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=True,
    supports_force_eplb=True,
)

QWEN4_A5_RC1_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="qwen4_a5",
    track="rc1",
    min_cann_version="9.3.0",
    supported_arch_families=_A5_ONLY_ARCHS,
    default_graph_capture="full_decode_only",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=True,
    supports_npugraph_ex=True,
    supports_sfa_dcp_sharded_indexer=True,
    supports_multistream_shared_expert=True,
    supports_gdn_mtp_recover_ssm=True,
    supports_mlapo=True,
    default_hccl_mode_by_arch=_A5_HCCL,
    source_ref="vllm-ascend@main:vllm_ascend/ops/triton/qwen4_exp/hc.py",
    supported_domains=_LLM_DOMAINS,
    default_feature_track="shipping",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=True,
    supports_super_kernel=True,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=False,
    supports_force_eplb=True,
)

QWEN4_A5_NIGHTLY_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="qwen4_a5",
    track="nightly",
    min_cann_version="9.3.0",
    supported_arch_families=_A5_ONLY_ARCHS,
    default_graph_capture="full_decode_only",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=True,
    supports_npugraph_ex=True,
    supports_sfa_dcp_sharded_indexer=True,
    supports_multistream_shared_expert=True,
    supports_gdn_mtp_recover_ssm=True,
    supports_mlapo=True,
    default_hccl_mode_by_arch=_A5_HCCL,
    source_ref="vllm-ascend@main:vllm_ascend/ops/triton/qwen4_exp/hc.py",
    supported_domains=_LLM_DOMAINS,
    default_feature_track="proposed",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=True,
    supports_super_kernel=True,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=False,
    supports_force_eplb=True,
    allowed_rewrite_tracks=("config", "framework"),
    allowed_rewrite_classes=frozenset({"shipping", "proposed_pr"}),
)

DIFFUSION_NATIVE_RC1_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="diffusion_native",
    track="rc1",
    min_cann_version="9.2.1",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="full",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=False,
    supports_npugraph_ex=False,
    supports_sfa_dcp_sharded_indexer=False,
    supports_multistream_shared_expert=False,
    supports_gdn_mtp_recover_ssm=False,
    supports_mlapo=False,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="mindie-sd@main:mindiesd/layers/attention/sparse_attention.py",
    supported_domains=_DIFFUSION_ONLY_DOMAINS,
    default_feature_track="shipping",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=False,
    supports_super_kernel=False,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=False,
    supports_force_eplb=False,
)

DIFFUSION_NATIVE_NIGHTLY_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="diffusion_native",
    track="nightly",
    min_cann_version="9.3.0",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="full",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=False,
    supports_npugraph_ex=True,
    supports_sfa_dcp_sharded_indexer=False,
    supports_multistream_shared_expert=False,
    supports_gdn_mtp_recover_ssm=False,
    supports_mlapo=False,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="mindie-sd@main:mindiesd/layers/attention/sparse_attention.py",
    supported_domains=_DIFFUSION_ONLY_DOMAINS,
    default_feature_track="shipping",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=False,
    supports_super_kernel=True,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=False,
    supports_force_eplb=False,
)

IDEAL_TARGET_RC1_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="ideal_target",
    track="rc1",
    min_cann_version="9.3.0",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="full_and_piecewise",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=True,
    supports_npugraph_ex=True,
    supports_sfa_dcp_sharded_indexer=True,
    supports_multistream_shared_expert=True,
    supports_gdn_mtp_recover_ssm=True,
    supports_mlapo=False,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py#ideal_target",
    supported_domains=_ALL_DOMAINS,
    default_feature_track="target",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=True,
    supports_super_kernel=True,
    supports_paired_sfa_qkv_iproj_tp=True,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=True,
    supports_force_eplb=True,
    allowed_rewrite_tracks=("config", "framework", "kernel_new", "kernel_tune"),
    allowed_rewrite_classes=frozenset({"shipping", "proposed_pr", "synthesized_target", "tiler_extension"}),
)

IDEAL_TARGET_NIGHTLY_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="ideal_target",
    track="nightly",
    min_cann_version="9.3.0",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="full_and_piecewise",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=True,
    supports_npugraph_ex=True,
    supports_sfa_dcp_sharded_indexer=True,
    supports_multistream_shared_expert=True,
    supports_gdn_mtp_recover_ssm=True,
    supports_mlapo=False,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py#ideal_target",
    supported_domains=_ALL_DOMAINS,
    default_feature_track="target",
    allows_graph_capture=True,
    allows_optional_fusions=True,
    supports_kv_trace=True,
    supports_super_kernel=True,
    supports_paired_sfa_qkv_iproj_tp=True,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=True,
    supports_force_eplb=True,
    allowed_rewrite_tracks=("config", "framework", "kernel_new", "kernel_tune"),
    allowed_rewrite_classes=frozenset({"shipping", "proposed_pr", "synthesized_target", "tiler_extension"}),
)

RAW_EAGER_RC1_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="raw_eager",
    track="rc1",
    min_cann_version="8.3",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="eager",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=False,
    supports_npugraph_ex=False,
    supports_sfa_dcp_sharded_indexer=False,
    supports_multistream_shared_expert=False,
    supports_gdn_mtp_recover_ssm=False,
    supports_mlapo=False,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="torch_npu@main:torch_npu/npu/graphs.py",
    supported_domains=_ALL_DOMAINS,
    default_feature_track="eager",
    allows_graph_capture=False,
    allows_optional_fusions=False,
    supports_kv_trace=False,
    supports_super_kernel=False,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=False,
    supports_force_eplb=False,
    allowed_rewrite_tracks=(),
    allowed_rewrite_classes=frozenset({"shipping"}),
)

RAW_EAGER_NIGHTLY_PROFILE: Final[StackProfileRule] = StackProfileRule(
    stack_id="raw_eager",
    track="nightly",
    min_cann_version="8.3",
    supported_arch_families=_ALL_ARCHS,
    default_graph_capture="eager",
    default_block_size=DEFAULT_KV_BLOCK_SIZE,
    default_index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    supports_megamoe_shared_fusion=False,
    supports_npugraph_ex=False,
    supports_sfa_dcp_sharded_indexer=False,
    supports_multistream_shared_expert=False,
    supports_gdn_mtp_recover_ssm=False,
    supports_mlapo=False,
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
    source_ref="torch_npu@main:torch_npu/npu/graphs.py",
    supported_domains=_ALL_DOMAINS,
    default_feature_track="eager",
    allows_graph_capture=False,
    allows_optional_fusions=False,
    supports_kv_trace=False,
    supports_super_kernel=False,
    supports_paired_sfa_qkv_iproj_tp=False,
    unprefixed_recurrent_embedding=False,
    supports_sparse_kv_offload=False,
    supports_force_eplb=False,
    allowed_rewrite_tracks=(),
    allowed_rewrite_classes=frozenset({"shipping"}),
)

_ALL_STACK_PROFILES: Final[tuple[StackProfileRule, ...]] = (
    VLLM_ASCEND_RC1_PROFILE,
    VLLM_ASCEND_NIGHTLY_PROFILE,
    QWEN4_A5_RC1_PROFILE,
    QWEN4_A5_NIGHTLY_PROFILE,
    DIFFUSION_NATIVE_RC1_PROFILE,
    DIFFUSION_NATIVE_NIGHTLY_PROFILE,
    IDEAL_TARGET_RC1_PROFILE,
    IDEAL_TARGET_NIGHTLY_PROFILE,
    RAW_EAGER_RC1_PROFILE,
    RAW_EAGER_NIGHTLY_PROFILE,
)

STACK_PROFILE_RULES: Final[Mapping[tuple[str, StackTrackId], StackProfileRule]] = MappingProxyType(
    {(profile.stack_id, profile.track): profile for profile in _ALL_STACK_PROFILES}
)

PROVIDER_CAPABILITY_RULES: Final[tuple[ProviderCapabilityRule, ...]] = (
    ProviderCapabilityRule(
        provider_id="cann_ops_megamoe",
        feature_id="fused_mc2_megamoe",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.3.0",
        required_for_shipping=True,
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    ProviderCapabilityRule(
        provider_id="cann_ops_transformer",
        feature_id="cann_ops_transformer",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=True,
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    ProviderCapabilityRule(
        provider_id="cann_ops_mla",
        feature_id="mla",
        arch_families=_ALL_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=True,
        source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/attention/mla_v1.py",
    ),
    ProviderCapabilityRule(
        provider_id="cann_ops_dsa",
        feature_id="dsa_indexer",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=True,
        source_ref="vllm-ascend@main:vllm_ascend/attention/sfa_v1.py",
    ),
    ProviderCapabilityRule(
        provider_id="cann_ops_gdn",
        feature_id="gdn",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=True,
        source_ref="vllm-ascend@main:vllm_ascend/ops/fla/chunk.py",
    ),
    ProviderCapabilityRule(
        provider_id="fla_npu",
        feature_id="kda",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=True,
        source_ref="vllm-ascend@main:vllm_ascend/ops/fla/kda.py",
    ),
    ProviderCapabilityRule(
        provider_id="cann_ops_mlapo",
        feature_id="mlapo",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=False,
        source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/attention/mla_v1.py",
    ),
    ProviderCapabilityRule(
        provider_id="cann_npugraph_ex",
        feature_id="npugraph_ex",
        arch_families=_A3_A5_ARCHS,
        min_cann_version="9.3.0",
        required_for_shipping=False,
        source_ref="vllm-ascend@main:vllm_ascend/compilation/acl_graph.py",
    ),
    ProviderCapabilityRule(
        provider_id="mindie_sd_ops",
        feature_id="diffusion_custom_ops",
        arch_families=_ALL_ARCHS,
        min_cann_version="9.2.1",
        required_for_shipping=False,
        source_ref="mindie-sd@main:mindiesd/layers/attention/sparse_attention.py",
    ),
)

ADMISSION_CONSTRAINT_RULES: Final[tuple[AdmissionConstraintRule, ...]] = (
    AdmissionConstraintRule(
        rule_id="ADM_ARCH_MXFP_REQUIRES_A5",
        constraint_kind="arch_quant",
        description="MXFP8, MXFP4, and FP8 compute/weight formats require Ascend A5 (Arch35).",
        severity="reject",
        source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/quantization/quant_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_STACK_ARCH_UNSUPPORTED",
        constraint_kind="stack_arch",
        description="Requested runtime stack does not support the target Ascend architecture family.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MC2_REQUIRES_A3_OR_A5_EP",
        constraint_kind="mc2_hardware",
        description="enable_fused_mc2 requires MoE model with EP > 1 on A3 or A5; otherwise downgrades to 0.",
        severity="downgrade",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported",
        constraint_kind="mc2_shared_gate",
        description="Ascend A5 W8A8 dynamic MegaMoE level-3 (fused_mc2=3) is unsupported and rejected before selection.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MC2_A5_FP8_L3_DOWNGRADE",
        constraint_kind="mc2_hardware",
        description="Ascend A5 block-FP8 MegaMoE level-3 (fused_mc2=3) downgrades to unfused V3 dispatch/combine (fused_mc2=0).",
        severity="downgrade",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MC2_HARDWARE_GUARDS",
        constraint_kind="mc2_hardware",
        description="CANN MC2 combine_quant_mode requires A5 and A3 hierarchical MC2 requires EP >= 16 aligned to 16.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MC2_SHARED_EXPERT_GATE_DOWNGRADE",
        constraint_kind="mc2_shared_gate",
        description=(
            "fused_mc2=3 (MegaMoe shared-expert fusion) requires an ungated shared expert on A5 "
            "with MegaMoe shared fusion support; otherwise conditionally downgrades to fused_mc2=2."
        ),
        severity="downgrade",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MC2_HIERARCHY_MUTEX",
        constraint_kind="mc2_hierarchy_mutex",
        description="enable_fused_mc2 is mutually exclusive with hierarchy MC2 communication and >512 experts.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MSO_MC2_MUTEX",
        constraint_kind="mso_mc2_mutex",
        description="multistream_shared_expert is mutually exclusive with active fused_mc2 > 0.",
        severity="downgrade",
        source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_BLOCK_SIZE_ALIGNMENT",
        constraint_kind="block_size_alignment",
        description="Allocator block_size must be a positive multiple of 16; index kernel block size caps at 128.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/attention/sfa_v1.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_HCCL_CCU_A5_ONLY",
        constraint_kind="pcp_dcp_compat",
        description="HCCL CCU_SCHED/CCU_MS expansion modes are supported on A5 only; A2/A3 require AIV/SDMA.",
        severity="reject",
        source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/distributed/parallel_state.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_SYNTHETIC_DRAFT_QUARANTINE",
        constraint_kind="synthetic_draft",
        description="Synthetic GQA draft models cannot enter certified_shipping production prediction.",
        severity="reject",
        source_ref="vllm-ascend@v0.19.0rc1:vllm_ascend/spec_decode/eagle_proposer.py",
    ),
    AdmissionConstraintRule(
        rule_id="P-22:sparse_kv_offload_requires_uncompressed_index_topk",
        constraint_kind="sparse_kv_offload",
        description="Sparse KV offload requires an uncompressed HF index_topk declaration (not compressed or QSA-only).",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="P-22:sparse_kv_offload_a2_a3_only",
        constraint_kind="sparse_kv_offload",
        description="Sparse KV offload is restricted to Ascend A2/A3 and rejected on A5 (950PR/950DT).",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_FORCE_EPLB_COMPATIBLE_COMM",
        constraint_kind="force_eplb",
        description="enable_force_eplb requires a qualified MoE communicator and realized transport (allgather/alltoall/mc2).",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ops/fused_moe/force_eplb.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_EXPERT_OFFLOAD_MUTEX",
        constraint_kind="expert_offload",
        description="Expert offload requires A5 single-rank execution (TP=DP=PP=PCP=DCP=EP=1) without MC2/MSO/EPLB.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_MIX_PLACEMENT_MUTEX",
        constraint_kind="mix_placement",
        description="Mix placement is mutually exclusive with shared_expert_dp and multistream_shared_expert.",
        severity="reject",
        source_ref="vllm-ascend@main:vllm_ascend/ascend_config.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_RAW_EAGER_NO_CAPTURE",
        constraint_kind="stack_capture",
        description="raw_eager stack disables graph capture, torch_compile, npugraph_ex, and optional fusions.",
        severity="downgrade",
        source_ref="torch_npu@main:torch_npu/npu/graphs.py",
    ),
    AdmissionConstraintRule(
        rule_id="ADM_DIFFUSION_NO_LLM_KV",
        constraint_kind="diffusion_domain",
        description="diffusion_native stack operates strictly on stateless DiT timesteps with zero LLM KV cache.",
        severity="reject",
        source_ref="mindie-sd@main:mindiesd/layers/attention/sparse_attention.py",
    ),
)

_PROVIDER_BY_FEATURE: Final[Mapping[str, ProviderCapabilityRule]] = MappingProxyType(
    {rule.feature_id: rule for rule in PROVIDER_CAPABILITY_RULES}
)
_QUANT_BY_METHOD: Final[Mapping[str, QuantCapabilityRule]] = MappingProxyType(
    {rule.quant_method: rule for rule in QUANT_CAPABILITY_RULES}
)
_ADMISSION_BY_ID: Final[Mapping[str, AdmissionConstraintRule]] = MappingProxyType(
    {rule.rule_id: rule for rule in ADMISSION_CONSTRAINT_RULES}
)
_FAMILY_BY_KEY: Final[Mapping[str, StructuralFamilyCapabilityRule]] = MappingProxyType(
    {rule.family_key: rule for rule in STRUCTURAL_FAMILY_CAPABILITY_RULES}
)


def normalize_stack_id(stack: str) -> str:
    """Normalize stack spellings (e.g. ``vllm-ascend`` -> ``vllm_ascend``)."""
    cleaned = stack.strip().lower().replace("-", "_")
    return cleaned if cleaned else DEFAULT_STACK_ID


def classify_stack_track(stack_pin: str) -> StackTrackId:
    """Map a declared ``stack_pin`` string onto the finite RC1 vs Nightly track table."""
    token = stack_pin.strip().lower()
    if not token:
        return "rc1"
    if (
        token in _NIGHTLY_TOKENS or modes.StackRelease.NIGHTLY in token
        or modes.VersionMarker.MAIN in token or modes.VersionMarker.DEV in token
        or modes.VersionMarker.VLLM_ASCEND_90F2E7B91 in token
        or modes.VersionMarker.VLLM_ASCEND_A28BBCCFD in token
    ):
        return "nightly"
    return "rc1"


def classify_stack_release(stack_pin: str) -> StackReleaseId:
    """Map a declared ``stack_pin`` or version string onto its finite versioned ``StackReleaseId``."""
    token = stack_pin.strip().lower()
    if not token:
        return "rc1"
    legacy = STACK_RELEASE_MANIFESTS[(modes.StackFramework.VLLM_ASCEND.value, modes.StackRelease.LEGACY_RC1.value)]
    if token == modes.StackRelease.LEGACY_RC1 or token.removeprefix("v").partition("@")[0] == legacy.upstream_version:
        return legacy.release_id
    if (
        modes.VersionMarker.VLLM_ASCEND_90F2E7B91 in token or modes.VersionMarker.RC2_DEV in token
        or token == modes.StackRelease.MOUNTED_DEV
    ):
        return "mounted_dev"
    for manifest in STACK_RELEASE_MANIFESTS.values():
        if manifest.parent_release_id == modes.StackRelease.NIGHTLY.value:
            pin_prefix = manifest.release_pin.split("@")[0].lower()
            if token == manifest.release_id or manifest.head_commit.lower() in token or pin_prefix in token:
                return manifest.release_id
    return "nightly" if classify_stack_track(token) == modes.StackRelease.NIGHTLY.value else "rc1"


def _normalize_framework_id(stack: str) -> StackFrameworkId:
    stack_key = normalize_stack_id(stack)
    for fw_id, _ in STACK_RELEASE_MANIFESTS:
        if fw_id == stack_key:
            return fw_id
    supported = ", ".join(sorted({fw_id for fw_id, _ in STACK_RELEASE_MANIFESTS}))
    raise invalid_value_error(
        "env.stack",
        stack,
        reason=f"Unsupported runtime stack {stack!r}.",
        suggested_fix=f"Choose a registered stack: {supported}.",
        code="SIM_RESOLVE_UNKNOWN_STACK",
    )


def resolve_stack_profile(stack: str, stack_pin: str) -> StackProfileRule:
    """Resolve the pinned declarative ``StackProfileRule`` from the finite 5-stack table."""
    stack_key = normalize_stack_id(stack)
    if stack_key == DEFAULT_STACK_ID and classify_stack_release(stack_pin) == modes.StackRelease.LEGACY_RC1.value:
        return VLLM_ASCEND_LEGACY_RC1_PROFILE
    track = classify_stack_track(stack_pin)
    profile = STACK_PROFILE_RULES.get((stack_key, track))
    if profile is None:
        supported = ", ".join(sorted({k[0] for k in STACK_PROFILE_RULES}))
        raise invalid_value_error(
            "env.stack",
            stack,
            reason=f"Unsupported runtime stack {stack!r}.",
            suggested_fix=f"Choose a registered stack: {supported}.",
            code="SIM_RESOLVE_UNKNOWN_STACK",
        )
    return profile


def lookup_trait_rules(
    trait_kind: TraitKind,
    trait_value: str,
    arch_family: ArchFamilyId,
    *,
    track: StackTrackId | None = None,
) -> tuple[TraitImplementationRule, ...]:
    """Return matching declarative trait -> implementation rules for ``arch_family`` and ``track``."""
    return tuple(
        rule
        for rule in TRAIT_IMPLEMENTATION_RULES
        if rule.trait_kind == trait_kind
        and rule.trait_value == trait_value
        and arch_family in rule.arch_families
        and (track is None or rule.min_track == modes.MinimumTrack.ANY.value or rule.min_track == track)
    )


def lookup_provider_rule(feature_id: str) -> ProviderCapabilityRule | None:
    """Return the provider requirement rule for ``feature_id`` if registered."""
    return _PROVIDER_BY_FEATURE.get(feature_id)


def lookup_quant_rule(quant_method: str) -> QuantCapabilityRule | None:
    """Return the finite quantization compatibility rule for ``quant_method``."""
    return _QUANT_BY_METHOD.get(quant_method.strip().lower())


def lookup_comm_rules(
    comm_kind: str,
    arch_family: ArchFamilyId,
    *,
    track: StackTrackId | None = None,
) -> tuple[CommCapabilityRule, ...]:
    """Return matching communication capability rules for ``comm_kind`` and ``arch_family``."""
    return tuple(
        rule
        for rule in COMM_CAPABILITY_RULES
        if rule.comm_kind == comm_kind
        and arch_family in rule.arch_families
        and (track is None or rule.min_track == modes.MinimumTrack.ANY.value or rule.min_track == track)
    )


def lookup_admission_rule(rule_id: str) -> AdmissionConstraintRule | None:
    """Return the registered admission constraint rule by ``rule_id``."""
    return _ADMISSION_BY_ID.get(rule_id)


def lookup_structural_family_rule(family_key: str) -> StructuralFamilyCapabilityRule | None:
    """Return the finite structural-family capability matrix entry by ``family_key``."""
    return _FAMILY_BY_KEY.get(family_key)


# ---------------------------------------------------------------------------
# Versioned StackPolicyBundle & Typed Mechanism Implementation Functions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StackPolicyBundle:
    """Versioned, strongly-typed policy bundle keyed by ``(framework, release, applicability_domain)``."""

    framework: StackFrameworkId
    release: StackReleaseId
    release_pin: str
    applicability_domain: ApplicabilityDomain
    profile: StackProfileRule
    release_manifest: StackReleaseManifest
    attention: AttentionMechanismPolicy
    mla: MlaMechanismPolicy
    moe: MoeMechanismPolicy
    linear: LinearMechanismPolicy
    sp_norm: SpNormMechanismPolicy
    speculation: SpeculationMechanismPolicy
    capture: CaptureMechanismPolicy
    quant_cache: QuantCachePolicy
    base_policy_key: StackPolicyKey | None = None
    overridden_mechanisms: tuple[PolicyMechanismKind, ...] = ()
    source_ref: str = ""

    @property
    def policy_key(self) -> StackPolicyKey:
        return StackPolicyKey(self.framework, self.release, self.applicability_domain)


def _build_rc1_mechanism_policies(
    profile: StackProfileRule,
    arch: ArchFamilyId,
) -> tuple[
    AttentionMechanismPolicy,
    MlaMechanismPolicy,
    MoeMechanismPolicy,
    LinearMechanismPolicy,
    SpNormMechanismPolicy,
    SpeculationMechanismPolicy,
    CaptureMechanismPolicy,
    QuantCachePolicy,
]:
    is_a5 = arch == modes.AscendFamily.A5
    is_a3 = arch == modes.AscendFamily.A3
    is_a3_or_a5 = arch in {modes.AscendFamily.A3, modes.AscendFamily.A5}
    allows_opt = profile.allows_optional_fusions
    attn = AttentionMechanismPolicy(
        allows_optional_fusions=allows_opt,
        supports_block_msa_prepare=is_a3_or_a5 and allows_opt,
        supports_native_region_csa_score=is_a5 and allows_opt,
        supports_qsa_split_kv_store=allows_opt and profile.stack_id != modes.StackFramework.IDEAL_TARGET,
        unfused_full_rope_qk_norm=False,
        clone_triton_rope_inputs=profile == VLLM_ASCEND_NIGHTLY_PROFILE,
        split_qkv_rope_flavor="simt" if is_a5 else "1d",
        splits_mixed_phase_fia=is_a5,
        supports_rainfusion_ada_bsa=not is_a5,
        select_qkv_norm_rope_mode=impl_select_qkv_norm_rope_mode,
        select_mixed_phase_fia_split=impl_select_mixed_phase_fia_split,
        source_ref=profile.source_ref,
    )
    mla = MlaMechanismPolicy(
        supports_mlapo=profile.supports_mlapo,
        supports_fused_sparse_projections=is_a3_or_a5 and allows_opt,
        supports_static_sparse_w8a8_prolog=is_a3 and allows_opt,
        allows_nope_decode_prolog_v4=False,
        supports_prolog_v4_mxfp8=is_a5 and allows_opt,
        int8_kv_requires_kv_view_split=is_a3,
        supports_nope_smla_metadata=is_a5 and allows_opt,
        prefers_mqsmla_weighted_pool_fallback=is_a3,
        supports_sfa_dcp_sharded_indexer=profile.supports_sfa_dcp_sharded_indexer,
        supports_paired_sfa_qkv_iproj_tp=profile.supports_paired_sfa_qkv_iproj_tp,
        select_prolog_mode=(
            impl_select_mla_prolog_a5 if is_a5
            else impl_select_mla_prolog_a3 if is_a3
            else impl_select_mla_prolog_disabled
        ),
        source_ref=profile.source_ref,
    )
    moe = MoeMechanismPolicy(
        supports_optional_fusions=allows_opt,
        supports_megamoe_shared_fusion=profile.supports_megamoe_shared_fusion,
        supports_multistream_shared_expert=profile.supports_multistream_shared_expert,
        supports_force_eplb=profile.supports_force_eplb,
        shared_swiglu_alignment_policy="strict_reject_unaligned",
        routed_gmm_swiglu_v2_always=is_a5,
        shared_situ_fusion_flavor=("none" if not allows_opt else ("mxfp8" if is_a5 else "int_dynamic")),
        # prepare_finalize.py at f76408ca and a28bbccfd: MC2 partitions a
        # replicated input before padding, unlike an already-sharded SP stream.
        mc2_split_before_pad=profile.stack_id == DEFAULT_STACK_ID,
        mc2_staged_needs_ep_count_padding=not is_a5,
        a3_w4a8_msd_grouped_down_eligible=is_a3,
        draft_mc2_emits_a5_dynamic_scales=is_a5,
        routed_situ_fusion_flavor=("none" if not allows_opt else ("mxfp8" if is_a5 else ("w4a8_dynamic" if is_a3 else "none"))),
        supports_fp8_block_quant=is_a5,
        supports_mxfp_quant=is_a5,
        supports_bf16_int8_weight_scale=is_a3_or_a5,
        supports_routed_int32_dequant_swiglu=not is_a5,
        supports_shared_int32_dequant_swiglu=allows_opt,
        shared_int32_excludes_swigluoai=is_a5,
        supports_routed_gmm_swiglu_quant_w4a8=not is_a5,
        supports_megamoe=is_a3_or_a5,
        supports_megamoe_level1_bf16=is_a3,
        supports_megamoe_int8_l3=is_a3,
        mc2_local_routing_v2=arch == modes.AscendFamily.A2,
        mc2_staged_uses_v3=is_a5,
        hardware_tier_id=arch,
        select_moe_comm_mode=(
            impl_select_moe_comm_a5 if is_a5
            else impl_select_moe_comm_a3 if is_a3
            else impl_select_moe_comm_a2
        ),
        select_shared_swiglu_fused=impl_select_shared_swiglu_rc1,
        select_draft_mc2_eligible=(
            impl_select_draft_mc2_disabled if not allows_opt
            else (impl_select_draft_mc2_a3_a5 if is_a3_or_a5 else impl_select_draft_mc2_a2)
        ),
        source_ref=profile.source_ref,
    )
    linear = LinearMechanismPolicy(
        supports_gdn_fla_decode=allows_opt,
        supports_fused_gdn_prepare=False,
        gdn_prefill_strategy=("packed_head_first" if is_a5 else ("chunked_5stage" if is_a3 else "packed")),
        causal_conv_prefill_uses_fn_abi=not is_a5,
        kda_accepts_strided_matmul=is_a5,
        kda_cache_decay_and_normalized_key=is_a5,
        unprefixed_recurrent_embedding=profile.unprefixed_recurrent_embedding,
        select_gdn_prefill_strategy=(
            impl_select_gdn_prefill_a5 if is_a5
            else (impl_select_gdn_prefill_a3 if is_a3 else impl_select_gdn_prefill_packed)
        ),
        source_ref=profile.source_ref,
    )
    sp_norm = SpNormMechanismPolicy(
        allows_optional_fusions=allows_opt,
        supports_static_act_quant_a3_pass=is_a3 and allows_opt,
        mrope_qk_gamma_shift_always=is_a5,
        prefers_gamma_shift_standalone_unit_offset=is_a5,
        allows_gemma_native_override_on_unit_offset=is_a5,
        expands_clipped_swiglu=is_a5,
        aligns_superkernel_moe_entry=is_a3 and allows_opt,
        supports_moe_default_sp=allows_opt and profile.stack_id != modes.StackFramework.IDEAL_TARGET,
        select_unit_offset_action=impl_select_unit_offset_a5 if is_a5 else impl_select_unit_offset_a2_a3,
        source_ref=profile.source_ref,
    )
    speculation = SpeculationMechanismPolicy(
        supports_gdn_mtp_recover_ssm=profile.supports_gdn_mtp_recover_ssm,
        supports_dflash_dspark=is_a3_or_a5,
        draft_supports_a5_dynamic_scales=is_a5,
        # HardwareCapability.MLA_FLASH and attention/utils.py::MLA_FLASH_SUPPORTED_Q_HEADS.
        draft_flash_mla_heads=(8, 12, 64, 96) if is_a5 else (),
        resolve_recover_ssm=impl_resolve_spec_recover_ssm,
        source_ref=profile.source_ref,
    )
    capture = CaptureMechanismPolicy(
        default_graph_capture=profile.default_graph_capture,
        allows_graph_capture=profile.allows_graph_capture,
        supports_torch_compile=profile.allows_graph_capture,
        supports_npugraph_ex=profile.supports_npugraph_ex,
        supports_super_kernel=profile.supports_super_kernel,
        supports_kv_trace=profile.supports_kv_trace,
        select_capture_bucket=impl_select_capture_bucket,
        source_ref=profile.source_ref,
    )
    quant_cache = QuantCachePolicy(
        default_block_size=profile.default_block_size,
        default_index_kernel_block_size=profile.default_index_kernel_block_size,
        default_hccl_mode=profile.default_hccl_mode(arch),
        supports_sparse_kv_offload=profile.supports_sparse_kv_offload and not is_a5,
        supports_a5_mxfp_composite=is_a5,
        prefers_weight_nz_on_int=not is_a5,
        auto_fp8_kv_for_v41_latent_mqa=is_a5,
        supports_fp8_kv_and_compute=is_a5,
        source_ref=profile.source_ref,
    )
    return attn, mla, moe, linear, sp_norm, speculation, capture, quant_cache


def _build_bundle_for_domain(
    framework: StackFrameworkId,
    release: StackReleaseId,
    domain: ApplicabilityDomain,
    profile: StackProfileRule,
    *,
    base_bundle: StackPolicyBundle | None = None,
) -> StackPolicyBundle:
    manifest = STACK_RELEASE_MANIFESTS[(framework, release)]
    if base_bundle is None:
        attn, mla, moe, linear, sp_norm, spec, cap, qc = _build_rc1_mechanism_policies(
            profile, domain.arch_family,
        )
        if framework == modes.StackFramework.IDEAL_TARGET.value:
            # The ideal rotary primitive prices rotation only. Keep Q/K RMSNorm
            # explicit instead of assigning a stack-specific split-QKV kernel to it.
            attn = replace(attn, unfused_full_rope_qk_norm=True)
            moe = replace(
                moe,
                shared_swiglu_alignment_policy="allow_unaligned",
                select_shared_swiglu_fused=impl_select_shared_swiglu_allow_all,
            )
        return StackPolicyBundle(
            framework=framework,
            release=release,
            release_pin=manifest.release_pin,
            applicability_domain=domain,
            profile=profile,
            release_manifest=manifest,
            attention=attn,
            mla=mla,
            moe=moe,
            linear=linear,
            sp_norm=sp_norm,
            speculation=spec,
            capture=cap,
            quant_cache=qc,
            base_policy_key=None,
            overridden_mechanisms=(),
            source_ref=manifest.source_ref,
        )

    # Reuse unchanged policies directly; override ONLY release-changed mechanisms.
    overridden: list[PolicyMechanismKind] = []
    attn = base_bundle.attention
    mla = base_bundle.mla
    moe = base_bundle.moe
    linear = base_bundle.linear
    sp_norm = base_bundle.sp_norm
    spec = base_bundle.speculation
    cap = base_bundle.capture
    qc = base_bundle.quant_cache
    is_a5 = domain.arch_family == modes.AscendFamily.A5
    is_a3_or_a5 = domain.arch_family in {modes.AscendFamily.A3, modes.AscendFamily.A5}

    if release != modes.StackRelease.RC1.value and base_bundle.release == modes.StackRelease.RC1.value:
        if profile.allows_optional_fusions and modes.ModelDomain.LLM in profile.supported_domains and framework != modes.StackFramework.IDEAL_TARGET.value:
            attn = replace(
                attn, unfused_full_rope_qk_norm=True, source_ref=profile.source_ref,
                clone_triton_rope_inputs=profile == VLLM_ASCEND_NIGHTLY_PROFILE,
            )
            overridden.append("attention")
            mla = replace(
                mla,
                allows_nope_decode_prolog_v4=is_a5,
                supports_sfa_dcp_sharded_indexer=profile.supports_sfa_dcp_sharded_indexer,
                supports_paired_sfa_qkv_iproj_tp=profile.supports_paired_sfa_qkv_iproj_tp,
                source_ref=profile.source_ref,
            )
            overridden.append("mla")
            moe = replace(
                moe,
                supports_megamoe_shared_fusion=profile.supports_megamoe_shared_fusion,
                shared_swiglu_alignment_policy="disable_on_unaligned",
                select_shared_swiglu_fused=impl_select_shared_swiglu_nightly,
                source_ref=profile.source_ref,
            )
            overridden.append("moe")
            linear = replace(
                linear,
                supports_fused_gdn_prepare=is_a3_or_a5 and manifest.supports_fused_gdn_prepare,
                unprefixed_recurrent_embedding=profile.unprefixed_recurrent_embedding,
                source_ref=profile.source_ref,
            )
            overridden.append("linear")
        if (
            cap.supports_npugraph_ex != profile.supports_npugraph_ex
            or cap.supports_super_kernel != profile.supports_super_kernel
            or cap.supports_kv_trace != profile.supports_kv_trace
        ):
            cap = replace(
                cap,
                supports_npugraph_ex=profile.supports_npugraph_ex,
                supports_super_kernel=profile.supports_super_kernel,
                supports_kv_trace=profile.supports_kv_trace,
                source_ref=profile.source_ref,
            )
            overridden.append("capture")
        if qc.supports_sparse_kv_offload != (profile.supports_sparse_kv_offload and not is_a5):
            qc = replace(
                qc,
                supports_sparse_kv_offload=profile.supports_sparse_kv_offload and not is_a5,
                source_ref=profile.source_ref,
            )
            overridden.append("quant_cache")
    if not manifest.supports_fused_gdn_prepare and linear.supports_fused_gdn_prepare:
        linear = replace(linear, supports_fused_gdn_prepare=False, source_ref=manifest.source_ref)
        if "linear" not in overridden:
            overridden.append("linear")

    return StackPolicyBundle(
        framework=framework,
        release=release,
        release_pin=manifest.release_pin,
        applicability_domain=domain,
        profile=profile,
        release_manifest=manifest,
        attention=attn,
        mla=mla,
        moe=moe,
        linear=linear,
        sp_norm=sp_norm,
        speculation=spec,
        capture=cap,
        quant_cache=qc,
        base_policy_key=base_bundle.policy_key,
        overridden_mechanisms=tuple(overridden),
        source_ref=manifest.source_ref,
    )


def _build_all_stack_policy_bundles() -> Mapping[StackPolicyKey, StackPolicyBundle]:
    bundles: dict[StackPolicyKey, StackPolicyBundle] = {}
    framework_specs: tuple[tuple[StackFrameworkId, tuple[StackReleaseId, ...]], ...] = (
        ("vllm_ascend", ("rc1", "nightly", "mounted_dev", "qwen4_preview")),
        ("qwen4_a5", ("rc1", "nightly", "qwen4_preview")),
        ("diffusion_native", ("rc1", "nightly")),
        ("ideal_target", ("rc1", "nightly")),
        ("raw_eager", ("rc1", "nightly")),
    )
    for fw, releases in framework_specs:
        rc1_profile = STACK_PROFILE_RULES[(fw, "rc1")]
        nightly_profile = STACK_PROFILE_RULES[(fw, "nightly")]
        for arch in sorted(rc1_profile.supported_arch_families):
            for wl_dom in sorted(rc1_profile.supported_domains):
                domain = ApplicabilityDomain(workload_domain=wl_dom, arch_family=arch)
                rc1_bundle = _build_bundle_for_domain(fw, "rc1", domain, rc1_profile)
                bundles[rc1_bundle.policy_key] = rc1_bundle
                if fw == DEFAULT_STACK_ID:
                    legacy = _build_bundle_for_domain(fw, "legacy_rc1", domain, VLLM_ASCEND_LEGACY_RC1_PROFILE)
                    bundles[legacy.policy_key] = legacy
                for rel in releases:
                    if rel == modes.StackRelease.RC1.value:
                        continue
                    rel_profile = nightly_profile
                    parent_bundle = rc1_bundle if rel == modes.StackRelease.NIGHTLY.value else bundles[StackPolicyKey(fw, "nightly", domain)]
                    bundles[StackPolicyKey(fw, rel, domain)] = _build_bundle_for_domain(
                        fw, rel, domain, rel_profile, base_bundle=parent_bundle,
                    )
    return MappingProxyType(bundles)


STACK_POLICY_BUNDLES: Final[Mapping[StackPolicyKey, StackPolicyBundle]] = _build_all_stack_policy_bundles()


def resolve_stack_policy_bundle(
    framework: str,
    release: str,
    applicability_domain: ApplicabilityDomain,
) -> StackPolicyBundle:
    """Resolve the versioned ``StackPolicyBundle`` for ``(framework, release, applicability_domain)``."""
    fw = _normalize_framework_id(framework)
    rel = classify_stack_release(release)
    if rel == modes.StackRelease.LEGACY_RC1.value and fw != DEFAULT_STACK_ID:
        rel = "rc1"
    profile = resolve_stack_profile(fw, release)
    if applicability_domain.arch_family not in profile.supported_arch_families:
        raise invalid_value_error(
            "hardware.sku",
            applicability_domain.arch_family,
            reason=f"Stack {fw!r} does not support Ascend arch {applicability_domain.arch_family!r}.",
            suggested_fix=f"Use one of {sorted(profile.supported_arch_families)} or switch env.stack.",
            code="SIM_RESOLVE_STACK_ARCH_UNSUPPORTED",
        )
    if applicability_domain.workload_domain not in profile.supported_domains:
        raise invalid_value_error(
            "model.domain",
            applicability_domain.workload_domain,
            reason=f"Stack {fw!r} does not support workload domain {applicability_domain.workload_domain!r}.",
            suggested_fix=f"Use one of {sorted(profile.supported_domains)} or switch env.stack.",
            code="SIM_RESOLVE_STACK_DOMAIN_UNSUPPORTED",
        )
    key = StackPolicyKey(fw, rel, applicability_domain)
    bundle = STACK_POLICY_BUNDLES.get(key)
    if bundle is None:
        raise invalid_value_error(
            "env.stack_pin",
            release,
            reason=f"Release {rel!r} is not registered for framework {fw!r}.",
            suggested_fix="Use rc1, nightly, or a pinned release supported by the framework.",
            code="SIM_RESOLVE_UNKNOWN_STACK_RELEASE",
        )
    return bundle


def compare_stack_policy_bundles(
    lhs: StackPolicyBundle,
    rhs: StackPolicyBundle,
) -> tuple[StackPolicyDelta, ...]:
    """Return a deterministic, bidirectional field-level delta between two ``StackPolicyBundle`` versions."""
    deltas: list[StackPolicyDelta] = []
    diff_attention_policies(lhs.attention, rhs.attention, deltas)
    diff_mla_policies(lhs.mla, rhs.mla, deltas)
    diff_moe_policies(lhs.moe, rhs.moe, deltas)
    diff_remaining_policies(
        lhs.linear, rhs.linear,
        lhs.sp_norm, rhs.sp_norm,
        lhs.speculation, rhs.speculation,
        lhs.capture, rhs.capture,
        lhs.quant_cache, rhs.quant_cache,
        deltas,
    )
    return tuple(deltas)


__all__ = [
    "ADMISSION_CONSTRAINT_RULES",
    "COMM_CAPABILITY_RULES",
    "DEFAULT_INDEX_KERNEL_BLOCK_SIZE",
    "DEFAULT_KV_BLOCK_SIZE",
    "DEFAULT_STACK_ID",
    "DEFAULT_STACK_PIN",
    "DIFFUSION_NATIVE_NIGHTLY_PROFILE",
    "DIFFUSION_NATIVE_RC1_PROFILE",
    "IDEAL_TARGET_NIGHTLY_PROFILE",
    "IDEAL_TARGET_RC1_PROFILE",
    "INDEX_KERNEL_BLOCK_ALIGN",
    "INDEX_KERNEL_BLOCK_MAX",
    "PAIRED_SFA_MIN_MANAGER_BLOCK",
    "PROVIDER_CAPABILITY_RULES",
    "QUANT_CAPABILITY_RULES",
    "QWEN4_A5_NIGHTLY_PROFILE",
    "QWEN4_A5_RC1_PROFILE",
    "RAW_EAGER_NIGHTLY_PROFILE",
    "RAW_EAGER_RC1_PROFILE",
    "STACK_POLICY_BUNDLES",
    "STACK_PROFILE_RULES",
    "STACK_RELEASE_MANIFESTS",
    "STRUCTURAL_FAMILY_CAPABILITY_RULES",
    "SUPPORTED_INDEX_KERNEL_BLOCK_SIZES",
    "TRAIT_IMPLEMENTATION_RULES",
    "VLLM_ASCEND_NIGHTLY_PROFILE",
    "VLLM_ASCEND_RC1_PROFILE",
    "AdmissionConstraintRule",
    "ApplicabilityDomain",
    "ArchFamilyId",
    "CommCapabilityRule",
    "ConstraintKind",
    "ConstraintSeverity",
    "PolicyMechanismKind",
    "ProviderCapabilityRule",
    "QuantCapabilityRule",
    "RuleMinTrack",
    "SourceBlobAnchor",
    "StackDomainId",
    "StackFrameworkId",
    "StackPolicyBundle",
    "StackPolicyKey",
    "StackProfileRule",
    "StackReleaseId",
    "StackReleaseManifest",
    "StackTrackId",
    "StructuralFamilyCapabilityRule",
    "TraitImplementationRule",
    "TraitKind",
    "classify_stack_release",
    "classify_stack_track",
    "compare_stack_policy_bundles",
    "lookup_admission_rule",
    "lookup_comm_rules",
    "lookup_provider_rule",
    "lookup_quant_rule",
    "lookup_structural_family_rule",
    "lookup_trait_rules",
    "normalize_stack_id",
    "resolve_stack_policy_bundle",
    "resolve_stack_profile",
]
