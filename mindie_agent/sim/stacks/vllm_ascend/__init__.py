# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM-Ascend runtime stack plugin package.

[Role] Export the complete ``vllm-ascend`` ``RuntimeStackAdapter``,
  ``LaunchConfigCodec``, 1:1 quantization & ``CacheStateABI`` policy,
  speculative/RecoverSSM rules, and packaged runtime profiles.
[Invariants] Strictly LLM/VLM scope; zero imports from ``mindie_sim.export``
  or ``mindie_sim.compose`` (AG010); acyclic internal module graph.
[Timeouts & Locks] Pure package re-exports; no I/O or locks at import time.
[Side-Effect Policy] Zero side effects at import time.
"""
from __future__ import annotations

from .adapter import VllmAscendStackAdapter
from .launch_codec import SCRIPT_AUDIT_SCHEMA, VllmAscendLaunchCodec
from .profiles import (
    DEFAULT_CHECKPOINTS_BY_MODEL_HW,
    FUSED_MC2_DISABLED,
    FUSED_MC2_DISPATCH_FFN_COMBINE,
    FUSED_MC2_MEGAMOE_ROUTED,
    FUSED_MC2_MEGAMOE_SHARED,
    MANIFEST_PATH,
    MANIFEST_SCHEMA,
    VLLM_ASCEND_REPO,
    VLLM_ASCEND_STACK_ID,
    ManifestBinding,
    default_checkpoint_repo,
    hardware_backend_kind,
    infer_model_workload_domain,
    load_manifest_bindings,
    load_vllm_ascend_manifest,
    normalize_canonical_model,
    normalize_hw_family,
    resolve_fused_mc2_and_mso,
    resolve_manifest_bindings,
    resolve_model_type,
    shipping_collective_policy,
    simulation_config,
    validate_vllm_ascend_quant_isa,
)
from .quant_policy import (
    CONSTRUCTOR_UNQUANTIZED_ROLES,
    QUANT_MODEL_PREFIX_MAPPINGS,
    QUANT_MODEL_SUBSTR_MAPPINGS,
    UPDATED_PACKED_MODULES_MAPPING,
    build_cache_state_abis,
    instantiate_runtime_quant_plan,
    map_quant_prefix,
    resolve_raw_tag_to_abi,
)
from .speculative import (
    ASCEND_FIA_MAX_DECODE_TOKENS,
    MAX_SPECULATIVE_TOKENS,
    SPECULATIVE_COMPANIONS,
    RecoverSsmPolicy,
    ResolvedSpeculativeCompanion,
    SpeculativeCompanion,
    VaServingRules,
    build_capture_bucket_rule,
    build_pd_spec_configs,
    build_post_accept_commits,
    build_va_serving_rules,
    clamp_fia_speculative_tokens,
    compute_aclgraph_capture_sizes,
    draft_invocation_count_for_method,
    is_hybrid_recurrent_model,
    is_multimodal_model,
    list_speculative_companions,
    normalize_capture_mode,
    resolve_recover_ssm_policy,
    resolve_speculative_companion,
    validate_aclgraph_capture_sizes,
)

__all__ = [
    "ASCEND_FIA_MAX_DECODE_TOKENS",
    "CONSTRUCTOR_UNQUANTIZED_ROLES",
    "DEFAULT_CHECKPOINTS_BY_MODEL_HW",
    "FUSED_MC2_DISABLED",
    "FUSED_MC2_DISPATCH_FFN_COMBINE",
    "FUSED_MC2_MEGAMOE_ROUTED",
    "FUSED_MC2_MEGAMOE_SHARED",
    "MANIFEST_PATH",
    "MANIFEST_SCHEMA",
    "MAX_SPECULATIVE_TOKENS",
    "QUANT_MODEL_PREFIX_MAPPINGS",
    "QUANT_MODEL_SUBSTR_MAPPINGS",
    "SCRIPT_AUDIT_SCHEMA",
    "SPECULATIVE_COMPANIONS",
    "UPDATED_PACKED_MODULES_MAPPING",
    "VLLM_ASCEND_REPO",
    "VLLM_ASCEND_STACK_ID",
    "ManifestBinding",
    "RecoverSsmPolicy",
    "ResolvedSpeculativeCompanion",
    "SpeculativeCompanion",
    "VaServingRules",
    "VllmAscendLaunchCodec",
    "VllmAscendStackAdapter",
    "build_cache_state_abis",
    "build_capture_bucket_rule",
    "build_pd_spec_configs",
    "build_post_accept_commits",
    "build_va_serving_rules",
    "clamp_fia_speculative_tokens",
    "compute_aclgraph_capture_sizes",
    "default_checkpoint_repo",
    "draft_invocation_count_for_method",
    "hardware_backend_kind",
    "infer_model_workload_domain",
    "instantiate_runtime_quant_plan",
    "is_hybrid_recurrent_model",
    "is_multimodal_model",
    "list_speculative_companions",
    "load_manifest_bindings",
    "load_vllm_ascend_manifest",
    "map_quant_prefix",
    "normalize_canonical_model",
    "normalize_capture_mode",
    "normalize_hw_family",
    "resolve_fused_mc2_and_mso",
    "resolve_manifest_bindings",
    "resolve_model_type",
    "resolve_raw_tag_to_abi",
    "resolve_recover_ssm_policy",
    "resolve_speculative_companion",
    "shipping_collective_policy",
    "simulation_config",
    "validate_aclgraph_capture_sizes",
    "validate_vllm_ascend_quant_isa",
]
