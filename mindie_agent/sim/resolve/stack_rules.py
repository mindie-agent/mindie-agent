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
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.types import FeatureTrackKind, GraphCaptureMode, HcclExpansionMode

from .stack_rules_matrix import (
    COMM_CAPABILITY_RULES as COMM_CAPABILITY_RULES,
)
from .stack_rules_matrix import (
    QUANT_CAPABILITY_RULES as QUANT_CAPABILITY_RULES,
)
from .stack_rules_matrix import (
    STRUCTURAL_FAMILY_CAPABILITY_RULES as STRUCTURAL_FAMILY_CAPABILITY_RULES,
)
from .stack_rules_matrix import (
    TRAIT_IMPLEMENTATION_RULES as TRAIT_IMPLEMENTATION_RULES,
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
    QuantCapabilityRule as QuantCapabilityRule,
)
from .stack_rules_matrix import (
    RuleMinTrack as RuleMinTrack,
)
from .stack_rules_matrix import (
    StackDomainId as StackDomainId,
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

_ALL_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A2", "A3", "A5"})
_A3_A5_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A3", "A5"})
_A5_ONLY_ARCHS: Final[frozenset[ArchFamilyId]] = frozenset({"A5"})
_LLM_DOMAINS: Final[frozenset[StackDomainId]] = frozenset({"llm", "vlm"})
_ALL_DOMAINS: Final[frozenset[StackDomainId]] = frozenset({"llm", "vlm", "diffusion"})
_DIFFUSION_ONLY_DOMAINS: Final[frozenset[StackDomainId]] = frozenset({"diffusion"})
_NIGHTLY_TOKENS: Final[frozenset[str]] = frozenset({"nightly", "main", "dev", "head", "next", "0744daac"})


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

    def default_hccl_mode(self, arch: ArchFamilyId) -> HcclExpansionMode:
        for arch_key, mode in self.default_hccl_mode_by_arch:
            if arch_key == arch:
                return mode
        return "AIV"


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


VLLM_ASCEND_RC1_PROFILE: Final[StackProfileRule] = StackProfileRule(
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
    default_hccl_mode_by_arch=(("A2", "AIV"), ("A3", "AIV"), ("A5", "CCU_SCHED")),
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
    default_hccl_mode_by_arch=(("A5", "CCU_SCHED"),),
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
    default_hccl_mode_by_arch=(("A5", "CCU_SCHED"),),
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
    if not token or "rc" in token:
        return "rc1"
    if token in _NIGHTLY_TOKENS or "nightly" in token or "main" in token or "dev" in token:
        return "nightly"
    return "rc1"


def resolve_stack_profile(stack: str, stack_pin: str) -> StackProfileRule:
    """Resolve the pinned declarative ``StackProfileRule`` from the finite 5-stack table."""
    stack_key = normalize_stack_id(stack)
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
        and (track is None or rule.min_track == "any" or rule.min_track == track)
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
        and (track is None or rule.min_track == "any" or rule.min_track == track)
    )


def lookup_admission_rule(rule_id: str) -> AdmissionConstraintRule | None:
    """Return the registered admission constraint rule by ``rule_id``."""
    return _ADMISSION_BY_ID.get(rule_id)


def lookup_structural_family_rule(family_key: str) -> StructuralFamilyCapabilityRule | None:
    """Return the finite structural-family capability matrix entry by ``family_key``."""
    return _FAMILY_BY_KEY.get(family_key)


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
    "STACK_PROFILE_RULES",
    "STRUCTURAL_FAMILY_CAPABILITY_RULES",
    "SUPPORTED_INDEX_KERNEL_BLOCK_SIZES",
    "TRAIT_IMPLEMENTATION_RULES",
    "VLLM_ASCEND_NIGHTLY_PROFILE",
    "VLLM_ASCEND_RC1_PROFILE",
    "AdmissionConstraintRule",
    "ArchFamilyId",
    "CommCapabilityRule",
    "ConstraintKind",
    "ConstraintSeverity",
    "ProviderCapabilityRule",
    "QuantCapabilityRule",
    "RuleMinTrack",
    "StackDomainId",
    "StackProfileRule",
    "StackTrackId",
    "StructuralFamilyCapabilityRule",
    "TraitImplementationRule",
    "TraitKind",
    "classify_stack_track",
    "lookup_admission_rule",
    "lookup_comm_rules",
    "lookup_provider_rule",
    "lookup_quant_rule",
    "lookup_structural_family_rule",
    "lookup_trait_rules",
    "normalize_stack_id",
    "resolve_stack_profile",
]
