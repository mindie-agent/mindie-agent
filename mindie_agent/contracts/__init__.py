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

__all__ = [
    "canonical_sha256",
    "lookup_sha256sum",
    "parse_sha256sums",
    "wheel_record_sha256",
    "reject_duplicate_keys",
    "extract_cann_version_from_text",
    "parse_cann_install_info",
    "a3_sibling_phy_id",
    "card_chip_to_phy_id",
    "is_a3_dual_die_aligned",
    "is_a3_tp_width",
    "is_contiguous",
    "is_contiguous_pow2",
    "is_power_of_two",
    "normalize_a3_dual_die_phy_ids",
    "partition_a3_siblings",
    "phy_id_to_card_chip",
    "SmiCommonObservation",
    "SmiDeviceObservation",
    "SmiInfo",
    "SmiMappingObservation",
    "SmiProcessObservation",
    "SmiTopologyRow",
    "SmiUsageObservation",
    "parse_hbm_usages_output",
    "parse_npu_smi_common",
    "parse_npu_smi_info",
    "parse_npu_smi_mapping",
    "parse_npu_smi_topology",
    "parse_npu_smi_usages",
    "HARDWARE_TOPOLOGY_ALIASES",
    "ChipFamily",
    "ComputeIsa",
    "detect_chip_family",
    "normalize_compute_isa",
    "normalize_soc_name",
    "resolve_ascend_sku",
    "HcclMode",
    "classify_hccl_mode",
    "is_loopback_value",
    "is_truthy",
    "parse_ascend_env_assignments",
    "ABI_SCHEMA", "AGENT_DIRECTIVE", "ATTENTION_CACHE_TYPES", "CONTRACT_FIELDS",
    "DTYPES", "FIELDS", "FUSED_TYPES", "FUSION_TYPES", "LAYOUT_BODY_TYPES",
    "MATRIX_BODY_TYPES", "MOE_FUSION_TYPES", "MQSMLA_KINDS",
    "NATIVE_BODY_TYPES", "NATIVE_CONTRACT_FAMILIES", "NATIVE_FAMILIES",
    "ONBOARDING_SCHEMA", "ONBOARDING_TARGETS", "ONBOARDING_STATUS",
    "QUANT_FUSION_TYPES", "QWEN4_HC_KINDS", "ROUTER_TYPES", "SSOT_OWNER_REPO",
    "SUBGRAPH_TYPES", "SUPPORTED_TYPES", "StructureTargetError",
    "StructureTargets", "_snapshot_structure_carrier",
    "attention_contract_diagnostic", "attention_contract_scope",
    "build_unmodeled_onboarding_hint", "event_signature",
    "fia_block_table_slot", "fused_contract_diagnostic", "fused_contract_scope",
    "fusion_contract_diagnostic", "fusion_contract_scope",
    "infer_subgraph_candidate", "layout_contract_diagnostic",
    "layout_contract_scope", "matrix_contract_diagnostic",
    "matrix_contract_scope", "mismatch_diagnostic", "moe_fusion_contract",
    "moe_fusion_scope", "native_abi_digest", "native_abi_from_contract",
    "native_abi_from_slots", "native_abi_identity", "native_abi_record",
    "native_call_signature_match", "native_contract_issue",
    "native_tensor_contract", "native_tensor_diagnostic",
    "observed_attention_contract", "observed_contract",
    "observed_contract_diagnostic", "observed_contract_scope",
    "observed_fused_contract", "observed_fusion_contract",
    "observed_layout_contract", "observed_matrix_contract",
    "observed_router_contract", "parse_paired_lanes", "quant_fusion_contract",
    "quant_fusion_scope", "router_contract_diagnostic", "router_contract_scope",
    "subgraph_contract", "subgraph_contract_scope",
    "ABI_ECOSYSTEMS",
    "AbiArityVariant",
    "AbiAttrArg",
    "AbiAttrKind",
    "AbiAttrTemplate",
    "AbiDerivationStatus",
    "AbiEcosystem",
    "AbiInvocationSpec",
    "AbiProvenance",
    "AbiScalarValue",
    "AbiSignatureRegistry",
    "AbiSignatureTemplate",
    "AbiSlotTemplate",
    "AbiSourceOrigin",
    "AbiTensorArg",
    "AbiTensorState",
    "AbiValueProvenance",
    "CallsiteFixedAttr",
    "CaptureContext",
    "DEFAULT_ABI_REGISTRY",
    "ECOSYSTEM_TEMPLATE_BUILDERS",
    "EXECUTION_CORE_NAMES",
    "build_abi_registry",
    "default_abi_registry",
    "derive_captured_abi_invocation",
    "lookup_abi_signature",
    "normalize_abi_dtype",
    "register_abi_templates",
    "validate_attr_value",
]
