# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical observed tensor, operator and subgraph contract vocabulary.

[Role]
  Publish the one ``mindie-sim`` surface that projects captured native tensor
  descriptors onto independently declared operator/subgraph contracts. Both
  ``mindie-sim`` parity tests and ``mindie-profiler`` lazy shims consume it.

[Invariants]
  * Every module here is pure metadata processing: no capture I/O, device
    context, profiler import or model-catalogue lookup.
  * Public names are re-exported unchanged; the barrel adds no second schema.
  * ``StructureTargetError`` is the only carrier-validation failure and stays
    a ``ValueError`` for callers that already treat bad payloads as data errors.
  * ``FIELDS``/``CONTRACT_FIELDS`` and ``NATIVE_FAMILIES``/
    ``NATIVE_CONTRACT_FAMILIES`` are alias pairs, never divergent copies.

[Timeouts & Locks]
  Import-time module loading only; no waits, timers or locks.

[Side-Effect Policy]
  Import performs no I/O and mutates no global registry.
"""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .abi_derivation import (
        CaptureContext,
        derive_captured_abi_invocation,
    )
    from .abi_invocation import (
        ABI_ECOSYSTEMS,
        AbiAttrArg,
        AbiAttrKind,
        AbiDerivationStatus,
        AbiEcosystem,
        AbiInvocationSpec,
        AbiProvenance,
        AbiScalarValue,
        AbiSourceOrigin,
        AbiTensorArg,
        AbiTensorState,
        AbiValueProvenance,
        normalize_abi_dtype,
        validate_attr_value,
    )
    from .abi_signatures import (
        DEFAULT_ABI_REGISTRY,
        ECOSYSTEM_TEMPLATE_BUILDERS,
        EXECUTION_CORE_NAMES,
        AbiArityVariant,
        AbiAttrTemplate,
        AbiSignatureRegistry,
        AbiSignatureTemplate,
        AbiSlotTemplate,
        CallsiteFixedAttr,
        build_abi_registry,
        default_abi_registry,
        lookup_abi_signature,
        register_abi_templates,
    )
    from .ascend_env import (
        HcclMode,
        classify_hccl_mode,
        is_loopback_value,
        is_truthy,
        parse_ascend_env_assignments,
    )
    from .ascend_identity import (
        HARDWARE_TOPOLOGY_ALIASES,
        ChipFamily,
        ComputeIsa,
        detect_chip_family,
        normalize_compute_isa,
        normalize_soc_name,
        resolve_ascend_sku,
    )
    from .ascend_smi import (
        SmiCommonObservation,
        SmiDeviceObservation,
        SmiInfo,
        SmiMappingObservation,
        SmiProcessObservation,
        SmiTopologyRow,
        SmiUsageObservation,
        parse_hbm_usages_output,
        parse_npu_smi_common,
        parse_npu_smi_info,
        parse_npu_smi_mapping,
        parse_npu_smi_topology,
        parse_npu_smi_usages,
    )
    from .ascend_topology import (
        a3_sibling_phy_id,
        card_chip_to_phy_id,
        is_a3_dual_die_aligned,
        is_a3_tp_width,
        is_contiguous,
        is_contiguous_pow2,
        is_power_of_two,
        normalize_a3_dual_die_phy_ids,
        partition_a3_siblings,
        phy_id_to_card_chip,
    )
    from .attention import (
        ATTENTION_CACHE_TYPES,
        MQSMLA_KINDS,
        attention_contract_diagnostic,
        attention_contract_scope,
        fia_block_table_slot,
        observed_attention_contract,
    )
    from .cann_abi import (
        extract_cann_version_from_text,
        parse_cann_install_info,
    )
    from .codec import (
        reject_duplicate_keys,
    )
    from .digest import (
        canonical_sha256,
        lookup_sha256sum,
        parse_sha256sums,
        wheel_record_sha256,
    )
    from .fusion import (
        FUSED_TYPES,
        FUSION_TYPES,
        QWEN4_HC_KINDS,
        SUBGRAPH_TYPES,
        fused_contract_diagnostic,
        fused_contract_scope,
        fusion_contract_diagnostic,
        fusion_contract_scope,
        observed_fused_contract,
        observed_fusion_contract,
        subgraph_contract,
        subgraph_contract_scope,
    )
    from .matrix import (
        MATRIX_BODY_TYPES,
        ROUTER_TYPES,
        matrix_contract_diagnostic,
        matrix_contract_scope,
        observed_matrix_contract,
        observed_router_contract,
        router_contract_diagnostic,
        router_contract_scope,
    )
    from .moe import (
        MOE_FUSION_TYPES,
        QUANT_FUSION_TYPES,
        moe_fusion_contract,
        moe_fusion_scope,
        quant_fusion_contract,
        quant_fusion_scope,
    )
    from .reconciliation import (
        ACCURACY_TIER_THRESHOLDS,
        CLOCK_SENSITIVE_PIPES,
        EXECUTION_SLICE_LABELS,
        LAW5_BUCKETS,
        MIN_KENDALL_TAU_B,
        OBSERVED_KERNEL_FAMILIES,
        P90,
        PMU_PIPES,
        RECONCILIATION_REPORT_SCHEMA_V2,
        RECONCILIATION_REPORT_SCHEMA_V3,
        SCORECARD_3D_SCHEMA_V1,
        AccuracyGateSummary,
        AlignmentCertification,
        AmbiguousObservedBatchGeometry,
        ClockIntervalSample,
        CounterfactualDeltaVerdict,
        DvfsEstimate,
        DvfsMode,
        ExpectedAttentionGeometry,
        ExpectedCollectiveGeometry,
        ExpectedHardwareProfile,
        ExpectedKernelSpec,
        ExpectedMatrixGeometry,
        ExpectedRegionSpec,
        ExpectedStepPlan,
        ExpectedStepSummary,
        ExpectedTensorLayout,
        FiveBucketShareParity,
        Law5BenchmarkVerdict,
        Law5Bucket,
        Law5TolerancePolicy,
        Law5VerdictStatus,
        Law5VolatilityBand,
        Layer1OpDiff,
        Layer2RegionDiff,
        Layer3CommDiff,
        Layer4HostBubbleDiff,
        LedgerSidecar,
        NonKernelJoinStatus,
        NonKernelRecordKind,
        ObservedCapturePair,
        ObservedKernelFamily,
        ObservedKernelPMU,
        ObservedKernelRecord,
        ObservedNonKernelRecord,
        ObservedStepAccounting,
        ObservedStepBundle,
        ObservedStepSelection,
        ObservedTraceStep,
        OccurrenceKey,
        OpResidualSummary,
        Qwen4ExpSyncEvidence,
        RaggedRowGeometryWitness,
        RawSignedInterval,
        ReconciliationBoundType,
        ReconciliationCaptureMode,
        ReconciliationCollectiveKind,
        ReconciliationCoreType,
        ReconciliationExecutionSlice,
        ReconciliationFabricTier,
        ReconciliationIntegrityError,
        ReconciliationReport,
        ReconciliationScope,
        ReconciliationStepPhase,
        ReconciliationTimingBasis,
        ReconciliationWaterfall,
        Scorecard3DReport,
        ScorecardFamilyRow,
        StepEvidence,
        SuperKernelAdmissionEvidence,
        TopologyRankVerdict,
        classify_observed_kernel_signature,
        effective_ape_pct,
        error_percent,
        execution_slice_for_capture_mode,
        grade_law5_summary,
        is_clock_sensitive_pipe,
        kendall_tau_b,
        percentile,
        within_law5_limit,
    )
    from .signatures import (
        NATIVE_BODY_TYPES,
        SUPPORTED_TYPES,
        event_signature,
        native_call_signature_match,
        observed_contract,
        observed_contract_diagnostic,
        observed_contract_scope,
        parse_paired_lanes,
    )
    from .vocabulary import (
        ABI_SCHEMA,
        AGENT_DIRECTIVE,
        CONTRACT_FIELDS,
        DTYPES,
        FIELDS,
        LAYOUT_BODY_TYPES,
        NATIVE_CONTRACT_FAMILIES,
        NATIVE_FAMILIES,
        ONBOARDING_SCHEMA,
        ONBOARDING_STATUS,
        ONBOARDING_TARGETS,
        SSOT_OWNER_REPO,
        StructureTargetError,
        StructureTargets,
        _snapshot_structure_carrier,
        build_unmodeled_onboarding_hint,
        infer_subgraph_candidate,
        layout_contract_diagnostic,
        layout_contract_scope,
        mismatch_diagnostic,
        native_abi_digest,
        native_abi_from_contract,
        native_abi_from_slots,
        native_abi_identity,
        native_abi_record,
        native_contract_issue,
        native_tensor_contract,
        native_tensor_diagnostic,
        observed_layout_contract,
    )

__all__ = [
    'canonical_sha256',
    'lookup_sha256sum',
    'parse_sha256sums',
    'wheel_record_sha256',
    'reject_duplicate_keys',
    'extract_cann_version_from_text',
    'parse_cann_install_info',
    'a3_sibling_phy_id',
    'card_chip_to_phy_id',
    'is_a3_dual_die_aligned',
    'is_a3_tp_width',
    'is_contiguous',
    'is_contiguous_pow2',
    'is_power_of_two',
    'normalize_a3_dual_die_phy_ids',
    'partition_a3_siblings',
    'phy_id_to_card_chip',
    'SmiCommonObservation',
    'SmiDeviceObservation',
    'SmiInfo',
    'SmiMappingObservation',
    'SmiProcessObservation',
    'SmiTopologyRow',
    'SmiUsageObservation',
    'parse_hbm_usages_output',
    'parse_npu_smi_common',
    'parse_npu_smi_info',
    'parse_npu_smi_mapping',
    'parse_npu_smi_topology',
    'parse_npu_smi_usages',
    'HARDWARE_TOPOLOGY_ALIASES',
    'ChipFamily',
    'ComputeIsa',
    'detect_chip_family',
    'normalize_compute_isa',
    'normalize_soc_name',
    'resolve_ascend_sku',
    'HcclMode',
    'classify_hccl_mode',
    'is_loopback_value',
    'is_truthy',
    'parse_ascend_env_assignments',
    'ABI_SCHEMA',
    'AGENT_DIRECTIVE',
    'ATTENTION_CACHE_TYPES',
    'CONTRACT_FIELDS',
    'DTYPES',
    'FIELDS',
    'FUSED_TYPES',
    'FUSION_TYPES',
    'LAYOUT_BODY_TYPES',
    'MATRIX_BODY_TYPES',
    'MOE_FUSION_TYPES',
    'MQSMLA_KINDS',
    'NATIVE_BODY_TYPES',
    'NATIVE_CONTRACT_FAMILIES',
    'NATIVE_FAMILIES',
    'ONBOARDING_SCHEMA',
    'ONBOARDING_TARGETS',
    'ONBOARDING_STATUS',
    'QUANT_FUSION_TYPES',
    'QWEN4_HC_KINDS',
    'ROUTER_TYPES',
    'SSOT_OWNER_REPO',
    'SUBGRAPH_TYPES',
    'SUPPORTED_TYPES',
    'StructureTargetError',
    'StructureTargets',
    '_snapshot_structure_carrier',
    'attention_contract_diagnostic',
    'attention_contract_scope',
    'build_unmodeled_onboarding_hint',
    'event_signature',
    'fia_block_table_slot',
    'fused_contract_diagnostic',
    'fused_contract_scope',
    'fusion_contract_diagnostic',
    'fusion_contract_scope',
    'infer_subgraph_candidate',
    'layout_contract_diagnostic',
    'layout_contract_scope',
    'matrix_contract_diagnostic',
    'matrix_contract_scope',
    'mismatch_diagnostic',
    'moe_fusion_contract',
    'moe_fusion_scope',
    'native_abi_digest',
    'native_abi_from_contract',
    'native_abi_from_slots',
    'native_abi_identity',
    'native_abi_record',
    'native_call_signature_match',
    'native_contract_issue',
    'native_tensor_contract',
    'native_tensor_diagnostic',
    'observed_attention_contract',
    'observed_contract',
    'observed_contract_diagnostic',
    'observed_contract_scope',
    'observed_fused_contract',
    'observed_fusion_contract',
    'observed_layout_contract',
    'observed_matrix_contract',
    'observed_router_contract',
    'parse_paired_lanes',
    'quant_fusion_contract',
    'quant_fusion_scope',
    'router_contract_diagnostic',
    'router_contract_scope',
    'subgraph_contract',
    'subgraph_contract_scope',
    'ABI_ECOSYSTEMS',
    'AbiArityVariant',
    'AbiAttrArg',
    'AbiAttrKind',
    'AbiAttrTemplate',
    'AbiDerivationStatus',
    'AbiEcosystem',
    'AbiInvocationSpec',
    'AbiProvenance',
    'AbiScalarValue',
    'AbiSignatureRegistry',
    'AbiSignatureTemplate',
    'AbiSlotTemplate',
    'AbiSourceOrigin',
    'AbiTensorArg',
    'AbiTensorState',
    'AbiValueProvenance',
    'CallsiteFixedAttr',
    'CaptureContext',
    'DEFAULT_ABI_REGISTRY',
    'ECOSYSTEM_TEMPLATE_BUILDERS',
    'EXECUTION_CORE_NAMES',
    'build_abi_registry',
    'default_abi_registry',
    'derive_captured_abi_invocation',
    'lookup_abi_signature',
    'normalize_abi_dtype',
    'register_abi_templates',
    'validate_attr_value',
    'ACCURACY_TIER_THRESHOLDS',
    'AccuracyGateSummary',
    'AlignmentCertification',
    'AmbiguousObservedBatchGeometry',
    'CLOCK_SENSITIVE_PIPES',
    'ClockIntervalSample',
    'CounterfactualDeltaVerdict',
    'DvfsEstimate',
    'DvfsMode',
    'EXECUTION_SLICE_LABELS',
    'ExpectedAttentionGeometry',
    'ExpectedCollectiveGeometry',
    'ExpectedHardwareProfile',
    'ExpectedKernelSpec',
    'ExpectedMatrixGeometry',
    'ExpectedRegionSpec',
    'ExpectedStepPlan',
    'ExpectedStepSummary',
    'ExpectedTensorLayout',
    'FiveBucketShareParity',
    'LAW5_BUCKETS',
    'Law5BenchmarkVerdict',
    'Law5Bucket',
    'Law5TolerancePolicy',
    'Law5VerdictStatus',
    'Law5VolatilityBand',
    'Layer1OpDiff',
    'Layer2RegionDiff',
    'Layer3CommDiff',
    'Layer4HostBubbleDiff',
    'LedgerSidecar',
    'MIN_KENDALL_TAU_B',
    'NonKernelJoinStatus',
    'NonKernelRecordKind',
    'OBSERVED_KERNEL_FAMILIES',
    'ObservedCapturePair',
    'ObservedKernelFamily',
    'ObservedKernelPMU',
    'ObservedKernelRecord',
    'ObservedNonKernelRecord',
    'ObservedStepAccounting',
    'ObservedStepBundle',
    'ObservedStepSelection',
    'ObservedTraceStep',
    'RaggedRowGeometryWitness',
    'RawSignedInterval',
    'SuperKernelAdmissionEvidence',
    'OccurrenceKey',
    'OpResidualSummary',
    'P90',
    'PMU_PIPES',
    'Qwen4ExpSyncEvidence',
    'RECONCILIATION_REPORT_SCHEMA_V2',
    'RECONCILIATION_REPORT_SCHEMA_V3',
    'ReconciliationBoundType',
    'ReconciliationCaptureMode',
    'ReconciliationCollectiveKind',
    'ReconciliationCoreType',
    'ReconciliationExecutionSlice',
    'ReconciliationFabricTier',
    'ReconciliationIntegrityError',
    'ReconciliationReport',
    'ReconciliationScope',
    'ReconciliationStepPhase',
    'ReconciliationTimingBasis',
    'ReconciliationWaterfall',
    'SCORECARD_3D_SCHEMA_V1',
    'Scorecard3DReport',
    'ScorecardFamilyRow',
    'StepEvidence',
    'TopologyRankVerdict',
    'classify_observed_kernel_signature',
    'effective_ape_pct',
    'error_percent',
    'execution_slice_for_capture_mode',
    'grade_law5_summary',
    'is_clock_sensitive_pipe',
    'kendall_tau_b',
    'percentile',
    'within_law5_limit',
]


def __getattr__(name: str) -> object:
    """Resolve contract exports lazily with zero Any/globals/vars reflection."""
    match name:
        case 'abi_derivation':
            from .abi_derivation import __name__ as _abi_derivation_fqn

            return sys.modules[_abi_derivation_fqn]
        case 'abi_invocation':
            from .abi_invocation import __name__ as _abi_invocation_fqn

            return sys.modules[_abi_invocation_fqn]
        case 'abi_signatures':
            from .abi_signatures import __name__ as _abi_signatures_fqn

            return sys.modules[_abi_signatures_fqn]
        case 'ascend_env':
            from .ascend_env import __name__ as _ascend_env_fqn

            return sys.modules[_ascend_env_fqn]
        case 'ascend_identity':
            from .ascend_identity import __name__ as _ascend_identity_fqn

            return sys.modules[_ascend_identity_fqn]
        case 'ascend_smi':
            from .ascend_smi import __name__ as _ascend_smi_fqn

            return sys.modules[_ascend_smi_fqn]
        case 'ascend_topology':
            from .ascend_topology import __name__ as _ascend_topology_fqn

            return sys.modules[_ascend_topology_fqn]
        case 'attention':
            from .attention import __name__ as _attention_fqn

            return sys.modules[_attention_fqn]
        case 'cann_abi':
            from .cann_abi import __name__ as _cann_abi_fqn

            return sys.modules[_cann_abi_fqn]
        case 'codec':
            from .codec import __name__ as _codec_fqn

            return sys.modules[_codec_fqn]
        case 'digest':
            from .digest import __name__ as _digest_fqn

            return sys.modules[_digest_fqn]
        case 'fusion':
            from .fusion import __name__ as _fusion_fqn

            return sys.modules[_fusion_fqn]
        case 'matrix':
            from .matrix import __name__ as _matrix_fqn

            return sys.modules[_matrix_fqn]
        case 'moe':
            from .moe import __name__ as _moe_fqn

            return sys.modules[_moe_fqn]
        case 'reconciliation':
            from .reconciliation import __name__ as _reconciliation_fqn

            return sys.modules[_reconciliation_fqn]
        case 'signatures':
            from .signatures import __name__ as _signatures_fqn

            return sys.modules[_signatures_fqn]
        case 'vocabulary':
            from .vocabulary import __name__ as _vocabulary_fqn

            return sys.modules[_vocabulary_fqn]
        case 'CaptureContext':
            from .abi_derivation import CaptureContext

            return CaptureContext
        case 'derive_captured_abi_invocation':
            from .abi_derivation import derive_captured_abi_invocation

            return derive_captured_abi_invocation
        case 'ABI_ECOSYSTEMS':
            from .abi_invocation import ABI_ECOSYSTEMS

            return ABI_ECOSYSTEMS
        case 'AbiAttrArg':
            from .abi_invocation import AbiAttrArg

            return AbiAttrArg
        case 'AbiAttrKind':
            from .abi_invocation import AbiAttrKind

            return AbiAttrKind
        case 'AbiDerivationStatus':
            from .abi_invocation import AbiDerivationStatus

            return AbiDerivationStatus
        case 'AbiEcosystem':
            from .abi_invocation import AbiEcosystem

            return AbiEcosystem
        case 'AbiInvocationSpec':
            from .abi_invocation import AbiInvocationSpec

            return AbiInvocationSpec
        case 'AbiProvenance':
            from .abi_invocation import AbiProvenance

            return AbiProvenance
        case 'AbiScalarValue':
            from .abi_invocation import AbiScalarValue

            return AbiScalarValue
        case 'AbiSourceOrigin':
            from .abi_invocation import AbiSourceOrigin

            return AbiSourceOrigin
        case 'AbiTensorArg':
            from .abi_invocation import AbiTensorArg

            return AbiTensorArg
        case 'AbiTensorState':
            from .abi_invocation import AbiTensorState

            return AbiTensorState
        case 'AbiValueProvenance':
            from .abi_invocation import AbiValueProvenance

            return AbiValueProvenance
        case 'normalize_abi_dtype':
            from .abi_invocation import normalize_abi_dtype

            return normalize_abi_dtype
        case 'validate_attr_value':
            from .abi_invocation import validate_attr_value

            return validate_attr_value
        case 'DEFAULT_ABI_REGISTRY':
            from .abi_signatures import DEFAULT_ABI_REGISTRY

            return DEFAULT_ABI_REGISTRY
        case 'ECOSYSTEM_TEMPLATE_BUILDERS':
            from .abi_signatures import ECOSYSTEM_TEMPLATE_BUILDERS

            return ECOSYSTEM_TEMPLATE_BUILDERS
        case 'EXECUTION_CORE_NAMES':
            from .abi_signatures import EXECUTION_CORE_NAMES

            return EXECUTION_CORE_NAMES
        case 'AbiArityVariant':
            from .abi_signatures import AbiArityVariant

            return AbiArityVariant
        case 'AbiAttrTemplate':
            from .abi_signatures import AbiAttrTemplate

            return AbiAttrTemplate
        case 'AbiSignatureRegistry':
            from .abi_signatures import AbiSignatureRegistry

            return AbiSignatureRegistry
        case 'AbiSignatureTemplate':
            from .abi_signatures import AbiSignatureTemplate

            return AbiSignatureTemplate
        case 'AbiSlotTemplate':
            from .abi_signatures import AbiSlotTemplate

            return AbiSlotTemplate
        case 'CallsiteFixedAttr':
            from .abi_signatures import CallsiteFixedAttr

            return CallsiteFixedAttr
        case 'build_abi_registry':
            from .abi_signatures import build_abi_registry

            return build_abi_registry
        case 'default_abi_registry':
            from .abi_signatures import default_abi_registry

            return default_abi_registry
        case 'lookup_abi_signature':
            from .abi_signatures import lookup_abi_signature

            return lookup_abi_signature
        case 'register_abi_templates':
            from .abi_signatures import register_abi_templates

            return register_abi_templates
        case 'HcclMode':
            from .ascend_env import HcclMode

            return HcclMode
        case 'classify_hccl_mode':
            from .ascend_env import classify_hccl_mode

            return classify_hccl_mode
        case 'is_loopback_value':
            from .ascend_env import is_loopback_value

            return is_loopback_value
        case 'is_truthy':
            from .ascend_env import is_truthy

            return is_truthy
        case 'parse_ascend_env_assignments':
            from .ascend_env import parse_ascend_env_assignments

            return parse_ascend_env_assignments
        case 'HARDWARE_TOPOLOGY_ALIASES':
            from .ascend_identity import HARDWARE_TOPOLOGY_ALIASES

            return HARDWARE_TOPOLOGY_ALIASES
        case 'ChipFamily':
            from .ascend_identity import ChipFamily

            return ChipFamily
        case 'ComputeIsa':
            from .ascend_identity import ComputeIsa

            return ComputeIsa
        case 'detect_chip_family':
            from .ascend_identity import detect_chip_family

            return detect_chip_family
        case 'normalize_compute_isa':
            from .ascend_identity import normalize_compute_isa

            return normalize_compute_isa
        case 'normalize_soc_name':
            from .ascend_identity import normalize_soc_name

            return normalize_soc_name
        case 'resolve_ascend_sku':
            from .ascend_identity import resolve_ascend_sku

            return resolve_ascend_sku
        case 'SmiCommonObservation':
            from .ascend_smi import SmiCommonObservation

            return SmiCommonObservation
        case 'SmiDeviceObservation':
            from .ascend_smi import SmiDeviceObservation

            return SmiDeviceObservation
        case 'SmiInfo':
            from .ascend_smi import SmiInfo

            return SmiInfo
        case 'SmiMappingObservation':
            from .ascend_smi import SmiMappingObservation

            return SmiMappingObservation
        case 'SmiProcessObservation':
            from .ascend_smi import SmiProcessObservation

            return SmiProcessObservation
        case 'SmiTopologyRow':
            from .ascend_smi import SmiTopologyRow

            return SmiTopologyRow
        case 'SmiUsageObservation':
            from .ascend_smi import SmiUsageObservation

            return SmiUsageObservation
        case 'parse_hbm_usages_output':
            from .ascend_smi import parse_hbm_usages_output

            return parse_hbm_usages_output
        case 'parse_npu_smi_common':
            from .ascend_smi import parse_npu_smi_common

            return parse_npu_smi_common
        case 'parse_npu_smi_info':
            from .ascend_smi import parse_npu_smi_info

            return parse_npu_smi_info
        case 'parse_npu_smi_mapping':
            from .ascend_smi import parse_npu_smi_mapping

            return parse_npu_smi_mapping
        case 'parse_npu_smi_topology':
            from .ascend_smi import parse_npu_smi_topology

            return parse_npu_smi_topology
        case 'parse_npu_smi_usages':
            from .ascend_smi import parse_npu_smi_usages

            return parse_npu_smi_usages
        case 'a3_sibling_phy_id':
            from .ascend_topology import a3_sibling_phy_id

            return a3_sibling_phy_id
        case 'card_chip_to_phy_id':
            from .ascend_topology import card_chip_to_phy_id

            return card_chip_to_phy_id
        case 'is_a3_dual_die_aligned':
            from .ascend_topology import is_a3_dual_die_aligned

            return is_a3_dual_die_aligned
        case 'is_a3_tp_width':
            from .ascend_topology import is_a3_tp_width

            return is_a3_tp_width
        case 'is_contiguous':
            from .ascend_topology import is_contiguous

            return is_contiguous
        case 'is_contiguous_pow2':
            from .ascend_topology import is_contiguous_pow2

            return is_contiguous_pow2
        case 'is_power_of_two':
            from .ascend_topology import is_power_of_two

            return is_power_of_two
        case 'normalize_a3_dual_die_phy_ids':
            from .ascend_topology import normalize_a3_dual_die_phy_ids

            return normalize_a3_dual_die_phy_ids
        case 'partition_a3_siblings':
            from .ascend_topology import partition_a3_siblings

            return partition_a3_siblings
        case 'phy_id_to_card_chip':
            from .ascend_topology import phy_id_to_card_chip

            return phy_id_to_card_chip
        case 'ATTENTION_CACHE_TYPES':
            from .attention import ATTENTION_CACHE_TYPES

            return ATTENTION_CACHE_TYPES
        case 'MQSMLA_KINDS':
            from .attention import MQSMLA_KINDS

            return MQSMLA_KINDS
        case 'attention_contract_diagnostic':
            from .attention import attention_contract_diagnostic

            return attention_contract_diagnostic
        case 'attention_contract_scope':
            from .attention import attention_contract_scope

            return attention_contract_scope
        case 'fia_block_table_slot':
            from .attention import fia_block_table_slot

            return fia_block_table_slot
        case 'observed_attention_contract':
            from .attention import observed_attention_contract

            return observed_attention_contract
        case 'extract_cann_version_from_text':
            from .cann_abi import extract_cann_version_from_text

            return extract_cann_version_from_text
        case 'parse_cann_install_info':
            from .cann_abi import parse_cann_install_info

            return parse_cann_install_info
        case 'reject_duplicate_keys':
            from .codec import reject_duplicate_keys

            return reject_duplicate_keys
        case 'canonical_sha256':
            from .digest import canonical_sha256

            return canonical_sha256
        case 'lookup_sha256sum':
            from .digest import lookup_sha256sum

            return lookup_sha256sum
        case 'parse_sha256sums':
            from .digest import parse_sha256sums

            return parse_sha256sums
        case 'wheel_record_sha256':
            from .digest import wheel_record_sha256

            return wheel_record_sha256
        case 'FUSED_TYPES':
            from .fusion import FUSED_TYPES

            return FUSED_TYPES
        case 'FUSION_TYPES':
            from .fusion import FUSION_TYPES

            return FUSION_TYPES
        case 'QWEN4_HC_KINDS':
            from .fusion import QWEN4_HC_KINDS

            return QWEN4_HC_KINDS
        case 'SUBGRAPH_TYPES':
            from .fusion import SUBGRAPH_TYPES

            return SUBGRAPH_TYPES
        case 'fused_contract_diagnostic':
            from .fusion import fused_contract_diagnostic

            return fused_contract_diagnostic
        case 'fused_contract_scope':
            from .fusion import fused_contract_scope

            return fused_contract_scope
        case 'fusion_contract_diagnostic':
            from .fusion import fusion_contract_diagnostic

            return fusion_contract_diagnostic
        case 'fusion_contract_scope':
            from .fusion import fusion_contract_scope

            return fusion_contract_scope
        case 'observed_fused_contract':
            from .fusion import observed_fused_contract

            return observed_fused_contract
        case 'observed_fusion_contract':
            from .fusion import observed_fusion_contract

            return observed_fusion_contract
        case 'subgraph_contract':
            from .fusion import subgraph_contract

            return subgraph_contract
        case 'subgraph_contract_scope':
            from .fusion import subgraph_contract_scope

            return subgraph_contract_scope
        case 'MATRIX_BODY_TYPES':
            from .matrix import MATRIX_BODY_TYPES

            return MATRIX_BODY_TYPES
        case 'ROUTER_TYPES':
            from .matrix import ROUTER_TYPES

            return ROUTER_TYPES
        case 'matrix_contract_diagnostic':
            from .matrix import matrix_contract_diagnostic

            return matrix_contract_diagnostic
        case 'matrix_contract_scope':
            from .matrix import matrix_contract_scope

            return matrix_contract_scope
        case 'observed_matrix_contract':
            from .matrix import observed_matrix_contract

            return observed_matrix_contract
        case 'observed_router_contract':
            from .matrix import observed_router_contract

            return observed_router_contract
        case 'router_contract_diagnostic':
            from .matrix import router_contract_diagnostic

            return router_contract_diagnostic
        case 'router_contract_scope':
            from .matrix import router_contract_scope

            return router_contract_scope
        case 'MOE_FUSION_TYPES':
            from .moe import MOE_FUSION_TYPES

            return MOE_FUSION_TYPES
        case 'QUANT_FUSION_TYPES':
            from .moe import QUANT_FUSION_TYPES

            return QUANT_FUSION_TYPES
        case 'moe_fusion_contract':
            from .moe import moe_fusion_contract

            return moe_fusion_contract
        case 'moe_fusion_scope':
            from .moe import moe_fusion_scope

            return moe_fusion_scope
        case 'quant_fusion_contract':
            from .moe import quant_fusion_contract

            return quant_fusion_contract
        case 'quant_fusion_scope':
            from .moe import quant_fusion_scope

            return quant_fusion_scope
        case 'ACCURACY_TIER_THRESHOLDS':
            from .reconciliation import ACCURACY_TIER_THRESHOLDS

            return ACCURACY_TIER_THRESHOLDS
        case 'CLOCK_SENSITIVE_PIPES':
            from .reconciliation import CLOCK_SENSITIVE_PIPES

            return CLOCK_SENSITIVE_PIPES
        case 'EXECUTION_SLICE_LABELS':
            from .reconciliation import EXECUTION_SLICE_LABELS

            return EXECUTION_SLICE_LABELS
        case 'LAW5_BUCKETS':
            from .reconciliation import LAW5_BUCKETS

            return LAW5_BUCKETS
        case 'MIN_KENDALL_TAU_B':
            from .reconciliation import MIN_KENDALL_TAU_B

            return MIN_KENDALL_TAU_B
        case 'OBSERVED_KERNEL_FAMILIES':
            from .reconciliation import OBSERVED_KERNEL_FAMILIES

            return OBSERVED_KERNEL_FAMILIES
        case 'P90':
            from .reconciliation import P90

            return P90
        case 'PMU_PIPES':
            from .reconciliation import PMU_PIPES

            return PMU_PIPES
        case 'RECONCILIATION_REPORT_SCHEMA_V2':
            from .reconciliation import RECONCILIATION_REPORT_SCHEMA_V2

            return RECONCILIATION_REPORT_SCHEMA_V2
        case 'RECONCILIATION_REPORT_SCHEMA_V3':
            from .reconciliation import RECONCILIATION_REPORT_SCHEMA_V3

            return RECONCILIATION_REPORT_SCHEMA_V3
        case 'SCORECARD_3D_SCHEMA_V1':
            from .reconciliation import SCORECARD_3D_SCHEMA_V1

            return SCORECARD_3D_SCHEMA_V1
        case 'AccuracyGateSummary':
            from .reconciliation import AccuracyGateSummary

            return AccuracyGateSummary
        case 'AlignmentCertification':
            from .reconciliation import AlignmentCertification

            return AlignmentCertification
        case 'AmbiguousObservedBatchGeometry':
            from .reconciliation import AmbiguousObservedBatchGeometry

            return AmbiguousObservedBatchGeometry
        case 'ClockIntervalSample':
            from .reconciliation import ClockIntervalSample

            return ClockIntervalSample
        case 'CounterfactualDeltaVerdict':
            from .reconciliation import CounterfactualDeltaVerdict

            return CounterfactualDeltaVerdict
        case 'DvfsEstimate':
            from .reconciliation import DvfsEstimate

            return DvfsEstimate
        case 'DvfsMode':
            from .reconciliation import DvfsMode

            return DvfsMode
        case 'ExpectedAttentionGeometry':
            from .reconciliation import ExpectedAttentionGeometry

            return ExpectedAttentionGeometry
        case 'ExpectedCollectiveGeometry':
            from .reconciliation import ExpectedCollectiveGeometry

            return ExpectedCollectiveGeometry
        case 'ExpectedHardwareProfile':
            from .reconciliation import ExpectedHardwareProfile

            return ExpectedHardwareProfile
        case 'ExpectedKernelSpec':
            from .reconciliation import ExpectedKernelSpec

            return ExpectedKernelSpec
        case 'ExpectedMatrixGeometry':
            from .reconciliation import ExpectedMatrixGeometry

            return ExpectedMatrixGeometry
        case 'ExpectedRegionSpec':
            from .reconciliation import ExpectedRegionSpec

            return ExpectedRegionSpec
        case 'ExpectedStepPlan':
            from .reconciliation import ExpectedStepPlan

            return ExpectedStepPlan
        case 'ExpectedStepSummary':
            from .reconciliation import ExpectedStepSummary

            return ExpectedStepSummary
        case 'ExpectedTensorLayout':
            from .reconciliation import ExpectedTensorLayout

            return ExpectedTensorLayout
        case 'FiveBucketShareParity':
            from .reconciliation import FiveBucketShareParity

            return FiveBucketShareParity
        case 'Law5BenchmarkVerdict':
            from .reconciliation import Law5BenchmarkVerdict

            return Law5BenchmarkVerdict
        case 'Law5Bucket':
            from .reconciliation import Law5Bucket

            return Law5Bucket
        case 'Law5TolerancePolicy':
            from .reconciliation import Law5TolerancePolicy

            return Law5TolerancePolicy
        case 'Law5VerdictStatus':
            from .reconciliation import Law5VerdictStatus

            return Law5VerdictStatus
        case 'Law5VolatilityBand':
            from .reconciliation import Law5VolatilityBand

            return Law5VolatilityBand
        case 'Layer1OpDiff':
            from .reconciliation import Layer1OpDiff

            return Layer1OpDiff
        case 'Layer2RegionDiff':
            from .reconciliation import Layer2RegionDiff

            return Layer2RegionDiff
        case 'Layer3CommDiff':
            from .reconciliation import Layer3CommDiff

            return Layer3CommDiff
        case 'Layer4HostBubbleDiff':
            from .reconciliation import Layer4HostBubbleDiff

            return Layer4HostBubbleDiff
        case 'LedgerSidecar':
            from .reconciliation import LedgerSidecar

            return LedgerSidecar
        case 'NonKernelJoinStatus':
            from .reconciliation import NonKernelJoinStatus

            return NonKernelJoinStatus
        case 'NonKernelRecordKind':
            from .reconciliation import NonKernelRecordKind

            return NonKernelRecordKind
        case 'ObservedCapturePair':
            from .reconciliation import ObservedCapturePair

            return ObservedCapturePair
        case 'ObservedKernelFamily':
            from .reconciliation import ObservedKernelFamily

            return ObservedKernelFamily
        case 'ObservedKernelPMU':
            from .reconciliation import ObservedKernelPMU

            return ObservedKernelPMU
        case 'ObservedKernelRecord':
            from .reconciliation import ObservedKernelRecord

            return ObservedKernelRecord
        case 'ObservedNonKernelRecord':
            from .reconciliation import ObservedNonKernelRecord

            return ObservedNonKernelRecord
        case 'ObservedStepAccounting':
            from .reconciliation import ObservedStepAccounting

            return ObservedStepAccounting
        case 'ObservedStepBundle':
            from .reconciliation import ObservedStepBundle

            return ObservedStepBundle
        case 'ObservedStepSelection':
            from .reconciliation import ObservedStepSelection

            return ObservedStepSelection
        case 'ObservedTraceStep':
            from .reconciliation import ObservedTraceStep

            return ObservedTraceStep
        case 'OccurrenceKey':
            from .reconciliation import OccurrenceKey

            return OccurrenceKey
        case 'OpResidualSummary':
            from .reconciliation import OpResidualSummary

            return OpResidualSummary
        case 'Qwen4ExpSyncEvidence':
            from .reconciliation import Qwen4ExpSyncEvidence

            return Qwen4ExpSyncEvidence
        case 'RaggedRowGeometryWitness':
            from .reconciliation import RaggedRowGeometryWitness

            return RaggedRowGeometryWitness
        case 'RawSignedInterval':
            from .reconciliation import RawSignedInterval

            return RawSignedInterval
        case 'ReconciliationBoundType':
            from .reconciliation import ReconciliationBoundType

            return ReconciliationBoundType
        case 'ReconciliationCaptureMode':
            from .reconciliation import ReconciliationCaptureMode

            return ReconciliationCaptureMode
        case 'ReconciliationCollectiveKind':
            from .reconciliation import ReconciliationCollectiveKind

            return ReconciliationCollectiveKind
        case 'ReconciliationCoreType':
            from .reconciliation import ReconciliationCoreType

            return ReconciliationCoreType
        case 'ReconciliationExecutionSlice':
            from .reconciliation import ReconciliationExecutionSlice

            return ReconciliationExecutionSlice
        case 'ReconciliationFabricTier':
            from .reconciliation import ReconciliationFabricTier

            return ReconciliationFabricTier
        case 'ReconciliationIntegrityError':
            from .reconciliation import ReconciliationIntegrityError

            return ReconciliationIntegrityError
        case 'ReconciliationReport':
            from .reconciliation import ReconciliationReport

            return ReconciliationReport
        case 'ReconciliationScope':
            from .reconciliation import ReconciliationScope

            return ReconciliationScope
        case 'ReconciliationStepPhase':
            from .reconciliation import ReconciliationStepPhase

            return ReconciliationStepPhase
        case 'ReconciliationTimingBasis':
            from .reconciliation import ReconciliationTimingBasis

            return ReconciliationTimingBasis
        case 'ReconciliationWaterfall':
            from .reconciliation import ReconciliationWaterfall

            return ReconciliationWaterfall
        case 'Scorecard3DReport':
            from .reconciliation import Scorecard3DReport

            return Scorecard3DReport
        case 'ScorecardFamilyRow':
            from .reconciliation import ScorecardFamilyRow

            return ScorecardFamilyRow
        case 'StepEvidence':
            from .reconciliation import StepEvidence

            return StepEvidence
        case 'SuperKernelAdmissionEvidence':
            from .reconciliation import SuperKernelAdmissionEvidence

            return SuperKernelAdmissionEvidence
        case 'TopologyRankVerdict':
            from .reconciliation import TopologyRankVerdict

            return TopologyRankVerdict
        case 'classify_observed_kernel_signature':
            from .reconciliation import classify_observed_kernel_signature

            return classify_observed_kernel_signature
        case 'effective_ape_pct':
            from .reconciliation import effective_ape_pct

            return effective_ape_pct
        case 'error_percent':
            from .reconciliation import error_percent

            return error_percent
        case 'execution_slice_for_capture_mode':
            from .reconciliation import execution_slice_for_capture_mode

            return execution_slice_for_capture_mode
        case 'grade_law5_summary':
            from .reconciliation import grade_law5_summary

            return grade_law5_summary
        case 'is_clock_sensitive_pipe':
            from .reconciliation import is_clock_sensitive_pipe

            return is_clock_sensitive_pipe
        case 'kendall_tau_b':
            from .reconciliation import kendall_tau_b

            return kendall_tau_b
        case 'percentile':
            from .reconciliation import percentile

            return percentile
        case 'within_law5_limit':
            from .reconciliation import within_law5_limit

            return within_law5_limit
        case 'NATIVE_BODY_TYPES':
            from .signatures import NATIVE_BODY_TYPES

            return NATIVE_BODY_TYPES
        case 'SUPPORTED_TYPES':
            from .signatures import SUPPORTED_TYPES

            return SUPPORTED_TYPES
        case 'event_signature':
            from .signatures import event_signature

            return event_signature
        case 'native_call_signature_match':
            from .signatures import native_call_signature_match

            return native_call_signature_match
        case 'observed_contract':
            from .signatures import observed_contract

            return observed_contract
        case 'observed_contract_diagnostic':
            from .signatures import observed_contract_diagnostic

            return observed_contract_diagnostic
        case 'observed_contract_scope':
            from .signatures import observed_contract_scope

            return observed_contract_scope
        case 'parse_paired_lanes':
            from .signatures import parse_paired_lanes

            return parse_paired_lanes
        case 'ABI_SCHEMA':
            from .vocabulary import ABI_SCHEMA

            return ABI_SCHEMA
        case 'AGENT_DIRECTIVE':
            from .vocabulary import AGENT_DIRECTIVE

            return AGENT_DIRECTIVE
        case 'CONTRACT_FIELDS':
            from .vocabulary import CONTRACT_FIELDS

            return CONTRACT_FIELDS
        case 'DTYPES':
            from .vocabulary import DTYPES

            return DTYPES
        case 'FIELDS':
            from .vocabulary import FIELDS

            return FIELDS
        case 'LAYOUT_BODY_TYPES':
            from .vocabulary import LAYOUT_BODY_TYPES

            return LAYOUT_BODY_TYPES
        case 'NATIVE_CONTRACT_FAMILIES':
            from .vocabulary import NATIVE_CONTRACT_FAMILIES

            return NATIVE_CONTRACT_FAMILIES
        case 'NATIVE_FAMILIES':
            from .vocabulary import NATIVE_FAMILIES

            return NATIVE_FAMILIES
        case 'ONBOARDING_SCHEMA':
            from .vocabulary import ONBOARDING_SCHEMA

            return ONBOARDING_SCHEMA
        case 'ONBOARDING_STATUS':
            from .vocabulary import ONBOARDING_STATUS

            return ONBOARDING_STATUS
        case 'ONBOARDING_TARGETS':
            from .vocabulary import ONBOARDING_TARGETS

            return ONBOARDING_TARGETS
        case 'SSOT_OWNER_REPO':
            from .vocabulary import SSOT_OWNER_REPO

            return SSOT_OWNER_REPO
        case 'StructureTargetError':
            from .vocabulary import StructureTargetError

            return StructureTargetError
        case 'StructureTargets':
            from .vocabulary import StructureTargets

            return StructureTargets
        case '_snapshot_structure_carrier':
            from .vocabulary import _snapshot_structure_carrier

            return _snapshot_structure_carrier
        case 'build_unmodeled_onboarding_hint':
            from .vocabulary import build_unmodeled_onboarding_hint

            return build_unmodeled_onboarding_hint
        case 'infer_subgraph_candidate':
            from .vocabulary import infer_subgraph_candidate

            return infer_subgraph_candidate
        case 'layout_contract_diagnostic':
            from .vocabulary import layout_contract_diagnostic

            return layout_contract_diagnostic
        case 'layout_contract_scope':
            from .vocabulary import layout_contract_scope

            return layout_contract_scope
        case 'mismatch_diagnostic':
            from .vocabulary import mismatch_diagnostic

            return mismatch_diagnostic
        case 'native_abi_digest':
            from .vocabulary import native_abi_digest

            return native_abi_digest
        case 'native_abi_from_contract':
            from .vocabulary import native_abi_from_contract

            return native_abi_from_contract
        case 'native_abi_from_slots':
            from .vocabulary import native_abi_from_slots

            return native_abi_from_slots
        case 'native_abi_identity':
            from .vocabulary import native_abi_identity

            return native_abi_identity
        case 'native_abi_record':
            from .vocabulary import native_abi_record

            return native_abi_record
        case 'native_contract_issue':
            from .vocabulary import native_contract_issue

            return native_contract_issue
        case 'native_tensor_contract':
            from .vocabulary import native_tensor_contract

            return native_tensor_contract
        case 'native_tensor_diagnostic':
            from .vocabulary import native_tensor_diagnostic

            return native_tensor_diagnostic
        case 'observed_layout_contract':
            from .vocabulary import observed_layout_contract

            return observed_layout_contract
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
