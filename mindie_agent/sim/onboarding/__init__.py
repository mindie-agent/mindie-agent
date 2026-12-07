# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standardized turnkey SKU and operator onboarding pipelines for ``mindie_sim``.

[Role] Expose immutable onboarding contracts, ISA-scoped ``TilingAxes`` +
  ``validate_abi`` cliff planning, single-Engine white-box scoring,
  ``mindie-profiler`` subgraph lowering & normalization, 4-stage New-SKU
  onboarding (``probe-soc``, ``calibrate-l0-and-fabric``, ``validate-512-400k``,
  ``verify-gates``, ``run-all``), and 4-stage New-Operator onboarding
  (``scaffold``, ``validate-contract``, ``generate-cliff-plan``,
  ``bench-and-score``, ``certify``, ``run-all``).
[Invariants] Zero device context initialization on import; zero duplicate
  primitive sealers; zero caller-supplied ``predicted_*``; zero
  ``service_regimes`` crutches; fails closed on silicon/profile conflict,
  train/heldout lineage leakage, or Lean dual-bound inversions.
[Timeouts & Locks] Pure re-exports; runtime stages enforce bounded timeouts.
[Side-Effect Policy] Zero side effects on import.
"""
from __future__ import annotations

from mindie_agent.sim.observations.acquisition import (
    acquire_coordinator_host_queue_lease,
    validate_host_queue_grant,
)

from .contracts import (
    ANCHOR_CONTEXT_GRID,
    ARCH_PRESET_22,
    ARCH_PRESET_35,
    CLIFF_PLAN_SCHEMA,
    COLD_RING_L2_MULTIPLIER,
    CONTEXT_MAX_TOKENS,
    CONTEXT_MIN_TOKENS,
    DEFAULT_CLEANUP_GRACE_S,
    DEFAULT_CLOCK_OPERATOR,
    DEFAULT_FABRIC_BUDGET_S,
    DEFAULT_HELDOUT_APE_THRESHOLD_PCT,
    DEFAULT_L0_BUDGET_S,
    DEFAULT_OUTER_TIMEOUT_S,
    DEFAULT_PHYSICAL_ATOL_NS,
    DEFAULT_PROBE_TIMEOUT_S,
    FORBIDDEN_CALLER_PREDICTION_KEYS,
    OFF_GRID_CLIFF_HELDOUT_GRID,
    OPERATOR_ONBOARDING_RECEIPT_SCHEMA,
    SKU_ONBOARDING_RECEIPT_SCHEMA,
    SOC_PROBE_SCHEMA,
    STANDARD_LEVEL_BOUNDARY_KINDS,
    TRAIN_OBSERVATION_MANIFEST_SCHEMA,
    VALID_CLOCK_OPERATORS,
    AbiDivisibilityRule,
    CliffBenchPlan,
    CliffPointSpec,
    GateCheckOutcome,
    LeanBoundCheckRow,
    OnboardingReceipt,
    OperatorCliffParameters,
    SiliconProfileConflict,
    SocProbeRecord,
    TilingAxes,
    TimeoutBudget,
    assert_sanitized_payload,
    build_capture_uri,
    check_lean_non_inversion,
    compute_receipt_sha256,
    default_topk_abi_rule,
    evaluate_abi_rejections,
    family_default_tiling_axes,
    program_dag_sha256,
    required_ranks_for_plan,
    sanitize_lease_for_receipt,
    sanitize_public_alias,
    sanitize_public_warning,
    seal_onboarding_receipt,
    synthesize_operator_cliff_plan,
    synthesize_sku_512_400k_plan,
    validate_abi,
    validate_parallel_topology,
    validate_strict_atol_ns,
    validate_strict_threshold_pct,
    verify_cliff_plan_integrity,
    verify_receipt_sha256,
)
from .operator_pipeline import (
    bench_and_score_operator,
    certify_operator,
    generate_operator_cliff_plan,
    run_operator_onboarding,
    scaffold_operator,
    validate_operator_contract,
)
from .profiler_normalizer import (
    assign_plan_point_level,
    build_profiler_subgraph_plan,
    extract_shape_dims,
    normalize_profiler_records,
    resolve_point_measured_binding,
    run_profiler_bench_subprocess,
    verify_actual_geometry_matches_plan,
)
from .sku_pipeline import (
    calibrate_l0_and_fabric,
    load_canonical_l0_sealer,
    parse_npu_smi_topology,
    parse_platform_config_ini,
    probe_soc,
    run_sku_onboarding,
    validate_512_400k,
    verify_idle_die_telemetry,
    verify_sku_gates,
)
from .whitebox_runner import (
    WhiteboxSpineRunner,
    eligible_replay_cases,
    score_sealed_gate_cases,
    temporary_scaffold_profile,
    validate_disjoint_lineage,
)

__all__ = ["ANCHOR_CONTEXT_GRID", "ARCH_PRESET_22", "ARCH_PRESET_35", "CLIFF_PLAN_SCHEMA", "COLD_RING_L2_MULTIPLIER", "CONTEXT_MAX_TOKENS",
    "CONTEXT_MIN_TOKENS", "DEFAULT_CLEANUP_GRACE_S", "DEFAULT_CLOCK_OPERATOR", "DEFAULT_FABRIC_BUDGET_S", "DEFAULT_HELDOUT_APE_THRESHOLD_PCT",
    "DEFAULT_L0_BUDGET_S", "DEFAULT_OUTER_TIMEOUT_S", "DEFAULT_PHYSICAL_ATOL_NS", "DEFAULT_PROBE_TIMEOUT_S", "FORBIDDEN_CALLER_PREDICTION_KEYS",
    "OFF_GRID_CLIFF_HELDOUT_GRID", "OPERATOR_ONBOARDING_RECEIPT_SCHEMA", "SKU_ONBOARDING_RECEIPT_SCHEMA", "SOC_PROBE_SCHEMA",
    "STANDARD_LEVEL_BOUNDARY_KINDS", "TRAIN_OBSERVATION_MANIFEST_SCHEMA", "VALID_CLOCK_OPERATORS", "AbiDivisibilityRule", "CliffBenchPlan",
    "CliffPointSpec", "GateCheckOutcome", "LeanBoundCheckRow", "OnboardingReceipt", "OperatorCliffParameters", "SiliconProfileConflict",
    "SocProbeRecord", "TilingAxes", "TimeoutBudget", "WhiteboxSpineRunner", "acquire_coordinator_host_queue_lease", "assert_sanitized_payload",
    "assign_plan_point_level", "bench_and_score_operator", "build_capture_uri", "build_profiler_subgraph_plan", "calibrate_l0_and_fabric",
    "certify_operator", "check_lean_non_inversion", "compute_receipt_sha256", "default_topk_abi_rule", "eligible_replay_cases",
    "evaluate_abi_rejections", "extract_shape_dims", "family_default_tiling_axes", "generate_operator_cliff_plan", "load_canonical_l0_sealer",
    "normalize_profiler_records", "parse_npu_smi_topology", "parse_platform_config_ini", "probe_soc", "program_dag_sha256", "required_ranks_for_plan",
    "resolve_point_measured_binding", "run_operator_onboarding", "run_profiler_bench_subprocess", "run_sku_onboarding", "sanitize_lease_for_receipt",
    "sanitize_public_alias", "sanitize_public_warning", "scaffold_operator", "score_sealed_gate_cases", "seal_onboarding_receipt",
    "synthesize_operator_cliff_plan", "synthesize_sku_512_400k_plan", "temporary_scaffold_profile", "validate_512_400k", "validate_abi",
    "validate_disjoint_lineage", "validate_host_queue_grant", "validate_operator_contract", "validate_parallel_topology", "validate_strict_atol_ns",
    "validate_strict_threshold_pct", "verify_actual_geometry_matches_plan", "verify_cliff_plan_integrity", "verify_idle_die_telemetry",
    "verify_receipt_sha256", "verify_sku_gates",]
