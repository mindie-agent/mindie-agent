# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MindIE profiler core: explicit-step Ascend DB/CSV accounting + C7 JSON.

[Role]
  Public package boundary for the compact profiler core.  Re-exports the
  analysis entry point, explicit window records, source-discovery helpers, and
  actionable error types.

[Invariants]
  * ``analyze_profile`` accepts measured windows, same-host streaming
    timings and automatic step or forward discovery. Only measured step
    markers or supplied labels identify scheduler steps.
  * The package exposes the C7 ``mindie-profile-summary/1`` dict as its
    cross-package interface; no external submodule is imported here.
  * ``analyze`` is a subpackage. The analysis callable is ``analyze_profile``.
  * Missing measurements are ``None``.

[Timeouts & Locks]
  Import-time only; bounded read budgets are owned by ``analyze`` and the
  source adapters.

[Side-Effect Policy]
  No I/O at import time. Analysis does not initiate network requests.
"""

from __future__ import annotations

import importlib
from typing import Any

from mindie_agent.profiler.sources.events import (
    PARSER_VERSION,
    REPORT_SCHEMA,
    Event,
    ProfilerError,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    SourceRef,
    Window,
)

__version__ = "0.5.18"

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "ADVISOR_SCHEMA": (".analyze.advisor_rules", "ADVISOR_SCHEMA"),
    "FUSION_PATTERN_RULES": (".analyze.advisor_rules", "FUSION_PATTERN_RULES"),
    "FusionPatternRule": (".analyze.advisor_rules", "FusionPatternRule"),
    "evaluate_advisor_rules": (".analyze.advisor_rules", "evaluate_advisor_rules"),
    "scan_aicpu_fallbacks": (".analyze.advisor_rules", "scan_aicpu_fallbacks"),
    "scan_alignment_and_mte_contention": (".analyze.advisor_rules", "scan_alignment_and_mte_contention"),
    "scan_fusible_operator_sequences": (".analyze.advisor_rules", "scan_fusible_operator_sequences"),
    "scan_host_sync_and_gc_freezes": (".analyze.advisor_rules", "scan_host_sync_and_gc_freezes"),
    "analyze": (".analyze", None),
    "analyze_profile": (".analyze.analyze", "analyze_profile"),
    "read_collective_readiness": (".analyze.collective_readiness", "read_collective_readiness"),
    "correlate_profile": (".analyze.correlate", "correlate_profile"),
    "attribute_cluster_stragglers_and_links": (".analyze.cross_rank", "attribute_cluster_stragglers_and_links"),
    "cross_rank_stats": (".analyze.cross_rank", "cross_rank_stats"),
    "evaluate_ep_load_balance": (".analyze.cross_rank", "evaluate_ep_load_balance"),
    "inventory_profile": (".analyze.inventory", "inventory_profile"),
    "inventory_phases": (".analyze.phases", "inventory_phases"),
    "CAPTURE_SCHEMA": (".capture.native_capture", "CAPTURE_SCHEMA"),
    "capture_profile": (".capture.native_capture", "capture_profile"),
    "prepare_standby_session": (".capture.native_capture", "prepare_standby_session"),
    "mark_capture_step": (".capture.native_capture_shm", "mark_capture_step"),
    "ACLGraphModelError": (".analyze.aclgraph_multistream", "ACLGraphModelError"),
    "ACLGraphWrapperModel": (".analyze.aclgraph_multistream", "ACLGraphWrapperModel"),
    "BreakableACLGraphWrapperModel": (".analyze.aclgraph_multistream", "BreakableACLGraphWrapperModel"),
    "CAPTURE_ERROR_CODE": (".analyze.aclgraph_multistream", "CAPTURE_ERROR_CODE"),
    "DIAGNOSTIC_CODES": (".analyze.aclgraph_multistream", "DIAGNOSTIC_CODES"),
    "Diagnostic": (".analyze.aclgraph_multistream", "Diagnostic"),
    "GraphMode": (".analyze.aclgraph_multistream", "GraphMode"),
    "HcclExpansion": (".analyze.aclgraph_multistream", "HcclExpansion"),
    "OLD_HDK_CAPTURE_MARKER": (".analyze.aclgraph_multistream", "OLD_HDK_CAPTURE_MARKER"),
    "ParallelRegion": (".analyze.aclgraph_multistream", "ParallelRegion"),
    "SQBudget": (".analyze.aclgraph_multistream", "SQBudget"),
    "STREAM_RESOURCE_MARKERS": (".analyze.aclgraph_multistream", "STREAM_RESOURCE_MARKERS"),
    "StreamInterval": (".analyze.aclgraph_multistream", "StreamInterval"),
    "StreamResourceExhausted": (".analyze.aclgraph_multistream", "StreamResourceExhausted"),
    "SuperKernelEligibility": (".analyze.aclgraph_multistream", "SuperKernelEligibility"),
    "UpdatableGraphModel": (".analyze.aclgraph_multistream", "UpdatableGraphModel"),
    "check_capture_budget": (".analyze.aclgraph_multistream", "check_capture_budget"),
    "check_superkernel_eligibility": (".analyze.aclgraph_multistream", "check_superkernel_eligibility"),
    "classify_capture_error": (".analyze.aclgraph_multistream", "classify_capture_error"),
    "diagnose_aclgraph_multistream": (".analyze.aclgraph_multistream", "diagnose_aclgraph_multistream"),
    "diagnose_region": (".analyze.aclgraph_multistream", "diagnose_region"),
    "effective_launch_floor_us": (".analyze.aclgraph_multistream", "effective_launch_floor_us"),
    "build_fabric_probe_plan": (".bench.fabric_probe", "build_fabric_probe_plan"),
    "fit_calibrated_fabric_profile": (".bench.fabric_probe", "fit_calibrated_fabric_profile"),
    "bind_captured_occurrence": (".abi.op_api_registry", "bind_captured_occurrence"),
    "inspect_op_abi": (".abi.op_api_registry", "inspect_op_abi"),
    "reconcile_four_layer": (".reconcile.engine", "reconcile_four_layer"),
    "estimate_dvfs": (".reconcile.dvfs", "estimate_dvfs"),
    "apply_piecewise_dvfs": (".reconcile.dvfs", "apply_piecewise_dvfs"),
    "read_kernel_details": (".reconcile.ingest", "read_kernel_details"),
    "select_steady_decode_step": (".reconcile.ingest", "select_steady_decode_step"),
    "align_kernels": (".reconcile.op_align", "align_kernels"),
    "dense_moe_mismatch": (".reconcile.op_align", "dense_moe_mismatch"),
    "classify_observed_kernel_signature": (".reconcile.classify", "classify_observed_kernel_signature"),
    "classify_observed_pmu_bottleneck": (".reconcile.classify", "classify_observed_pmu_bottleneck"),
    "ACLGraphLaunchConfig": (".sources.profiler_configs", "ACLGraphLaunchConfig"),
    "AdvisorConfig": (".sources.profiler_configs", "AdvisorConfig"),
    "CorrelationConfig": (".sources.profiler_configs", "CorrelationConfig"),
    "FusionRuleConfig": (".sources.profiler_configs", "FusionRuleConfig"),
    "MemoryForensicsConfig": (".sources.profiler_configs", "MemoryForensicsConfig"),
    "SimBridgeBottleneckPolicy": (".sources.profiler_configs", "SimBridgeBottleneckPolicy"),
    "StructuralInferenceConfig": (".sources.profiler_configs", "StructuralInferenceConfig"),
    "export_sim_case": (".sim_export.sim_bridge", "export_sim_case"),
    "discover_rank_sources": (".analyze.segment", "discover_rank_sources"),
    "find_csv_candidates": (".analyze.segment", "find_csv_candidates"),
    "find_db_candidates": (".analyze.segment", "find_db_candidates"),
    "find_trace_candidates": (".analyze.segment", "find_trace_candidates"),
    "load_steps_file": (".analyze.segment", "load_steps_file"),
    "parse_step_windows": (".analyze.segment", "parse_step_windows"),
    "parse_windows": (".analyze.segment", "parse_windows"),
    "resolve_ranks": (".analyze.segment", "resolve_ranks"),
    "iter_trace_events": (".sources.sources_trace_stream", "iter_trace_events"),
    "run_sql": (".sources.sql", "run_sql"),
    "record_decode_requests": (".sources.request_timings", "record_decode_requests"),
    "capture_decode_requests": (".capture.decode", "capture_decode_requests"),
    "start_profile": (".capture.collect", "start_profile"),
    "stop_profile": (".capture.collect", "stop_profile"),
    "L1ScorecardSummary": (".compare.scorecard_3d", "L1ScorecardSummary"),
    "L2SubgraphSample": (".compare.scorecard_3d", "L2SubgraphSample"),
    "L2SubgraphSummary": (".compare.scorecard_3d", "L2SubgraphSummary"),
    "L3ModeComparisonRow": (".compare.scorecard_3d", "L3ModeComparisonRow"),
    "L3ModePairSummary": (".compare.scorecard_3d", "L3ModePairSummary"),
    "ScorecardSample": (".compare.scorecard_3d", "ScorecardSample"),
    "format_scorecard_table": (".compare.scorecard_3d", "format_scorecard_table"),
    "map_pred_bound_to_pmu_bucket": (".compare.scorecard_3d", "map_pred_bound_to_pmu_bucket"),
    "score_l1_truth": (".compare.scorecard_3d", "score_l1_truth"),
    "score_reconciliation_reports": (".compare.scorecard_3d", "score_reconciliation_reports"),
    "score_rescore_payload": (".compare.scorecard_3d", "score_rescore_payload"),
    "score_samples": (".compare.scorecard_3d", "score_samples"),
    "summarize_l2_subgraphs": (".compare.scorecard_3d", "summarize_l2_subgraphs"),
    "summarize_l3_mode_pairs": (".compare.scorecard_3d", "summarize_l3_mode_pairs"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        module = importlib.import_module(mod_name, __name__)
        value = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "ADVISOR_SCHEMA",
    "CAPTURE_SCHEMA",
    "FUSION_PATTERN_RULES",
    "FusionPatternRule",
    "PARSER_VERSION",
    "REPORT_SCHEMA",
    "Event",
    "ProfilerError",
    "ProfilerQueryError",
    "ProfilerSchemaError",
    "ProfilerUsageError",
    "SourceRef",
    "Window",
    "analyze",
    "analyze_profile",
    "attribute_cluster_stragglers_and_links",
    "capture_profile",
    "correlate_profile",
    "cross_rank_stats",
    "discover_rank_sources",
    "evaluate_advisor_rules",
    "evaluate_ep_load_balance",
    "export_sim_case",
    "find_csv_candidates",
    "find_db_candidates",
    "find_trace_candidates",
    "inventory_profile",
    "inventory_phases",
    "iter_trace_events",
    "load_steps_file",
    "mark_capture_step",
    "parse_step_windows",
    "parse_windows",
    "prepare_standby_session",
    "read_collective_readiness",
    "resolve_ranks",
    "run_sql",
    "record_decode_requests",
    "capture_decode_requests",
    "start_profile",
    "stop_profile",
    "scan_aicpu_fallbacks",
    "scan_alignment_and_mte_contention",
    "scan_fusible_operator_sequences",
    "scan_host_sync_and_gc_freezes",
    "ACLGraphLaunchConfig",
    "ACLGraphModelError",
    "ACLGraphWrapperModel",
    "AdvisorConfig",
    "BreakableACLGraphWrapperModel",
    "CAPTURE_ERROR_CODE",
    "CorrelationConfig",
    "DIAGNOSTIC_CODES",
    "Diagnostic",
    "FusionRuleConfig",
    "GraphMode",
    "HcclExpansion",
    "MemoryForensicsConfig",
    "OLD_HDK_CAPTURE_MARKER",
    "ParallelRegion",
    "SQBudget",
    "STREAM_RESOURCE_MARKERS",
    "SimBridgeBottleneckPolicy",
    "StreamInterval",
    "StreamResourceExhausted",
    "StructuralInferenceConfig",
    "SuperKernelEligibility",
    "UpdatableGraphModel",
    "bind_captured_occurrence",
    "build_fabric_probe_plan",
    "check_capture_budget",
    "check_superkernel_eligibility",
    "classify_capture_error",
    "classify_observed_kernel_signature",
    "classify_observed_pmu_bottleneck",
    "reconcile_four_layer",
    "estimate_dvfs",
    "apply_piecewise_dvfs",
    "read_kernel_details",
    "select_steady_decode_step",
    "align_kernels",
    "dense_moe_mismatch",
    "diagnose_aclgraph_multistream",
    "diagnose_region",
    "effective_launch_floor_us",
    "fit_calibrated_fabric_profile",
    "inspect_op_abi",
    "L1ScorecardSummary",
    "L2SubgraphSample",
    "L2SubgraphSummary",
    "L3ModeComparisonRow",
    "L3ModePairSummary",
    "ScorecardSample",
    "format_scorecard_table",
    "map_pred_bound_to_pmu_bucket",
    "score_l1_truth",
    "score_reconciliation_reports",
    "score_rescore_payload",
    "score_samples",
    "summarize_l2_subgraphs",
    "summarize_l3_mode_pairs",
    "__version__",
]
