# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Eligibility, static resource accounting and per-region launch budgets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mindie_agent.contracts.kernel import (
    NATIVE_ASSET_FILENAMES,
    NATIVE_ASSET_MANIFEST,
    TILING_ABI_V2_LAYOUTS,
    UINT64_MAX,
    Access,
    Allocation,
    BlockKernelDispatch,
    Buffer,
    BuildArtifact,
    BuildMode,
    BuildPurpose,
    Capability,
    Capacity,
    CoverageDenominators,
    GateCode,
    GraphBinding,
    KernelCutSpec,
    KernelScope,
    LinearityPoint,
    MatchStatus,
    Memory,
    MicrokernelBenchmark,
    MicrokernelKind,
    Peak,
    PhysicsReport,
    PhysicsTarget,
    RegionSpec,
    ScheduleCandidate,
    SiliconTier,
    SplitKReductionSpec,
    StageTiming,
    StepBinding,
    SublayerKind,
    SyncKind,
    SyncUse,
    TilingOverheadBudgetGate,
    VariantSpec,
    Verdict,
    Verdicts,
)
from mindie_agent.contracts.reconciliation import ExpectedStepPlan, ObservedKernelRecord
from mindie_agent.contracts.tiling_meta import OverheadDispatchAccounting
from mindie_agent.kernel.attribution import (
    ActiveLoadBuffer,
    HitLoadCrossCheck,
    derive_physical_symbol,
    derive_variant_digest,
    parse_physical_symbol,
    physical_symbol_for_variant,
    reverse_attribute_tasks,
    validate_physical_symbol_elf,
    verify_hit_receipt_against_device_loads,
    verify_jit_run,
)
from mindie_agent.kernel.build import (
    debug_trace_build_request,
    debug_trace_shared_lib_request,
    probe_software_availability,
    probe_target_environment,
    resolve_build_purpose,
    validate_sku_build_flags,
)
from mindie_agent.kernel.comm_fusion import (
    DualDieProtocolSession,
    PeerChannelStateMachine,
    ProtocolViolationError,
    align_up,
    build_handshake_offers_from_route,
    comm_dtype_spec,
    compute_causal_overlap,
    compute_deepep_record_bytes,
    compute_deepep_sqes_and_wqebbs,
    compute_route_conservation,
    dry_run_comm_fusion_plan,
    evaluate_stage_progression,
    interval_intersection_length,
    interval_union_length,
    merge_intervals,
    minimal_dedup_counterexample_plans,
    require_backend_available,
    resolve_fabric_capability_matrix,
    static_fabric_capabilities,
    summarize_slowest_rank_latencies,
    verify_prelaunch_handshake,
)
from mindie_agent.kernel.compile_diagnostics import (
    CompileDiagnosisReport,
    CompileDiagnosticFinding,
    diagnose_compile_log,
    diagnose_compile_log_file,
)
from mindie_agent.kernel.debug_trace import (
    DEBUG_TRACE_MAGIC,
    DEBUG_TRACE_SCHEMA,
    DEFAULT_DEBUG_TRACE_BUDGET_BYTES,
    DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT,
    DebugTraceRecord,
    DebugTraceRecordKind,
    DebugTraceReport,
    DebugTraceSourceAudit,
    audit_debug_trace_source,
    encode_debug_trace_binary,
    inspect_debug_trace_artifact,
    parse_debug_trace_binary,
    parse_debug_trace_json,
    parse_debug_trace_text,
)
from mindie_agent.kernel.evaluate import (
    MIN_FUSION_CAPTURE_EFFICIENCY,
    MIN_LINEARITY_NEIGHBOR_RATIO,
    MIN_OVERLAP,
    MultiRankServiceTraceDelta,
    RooflineScorecard,
    evaluate_fusion_capture,
    evaluate_linearity,
    evaluate_microkernel,
    evaluate_overlap,
    evaluate_sanitizer_gate,
    evaluate_schedules,
    evaluate_silicon,
    evaluate_silicon_decoupled,
    evaluate_stride_diagnostic,
    evaluate_sublayer_dispatch,
    evaluate_universal_bench,
    extract_multi_rank_service_trace_delta,
    extract_service_trace_delta,
)
from mindie_agent.kernel.general_templates import (
    DTYPE_TOLERANCES,
    TEMPLATE_NUMERICAL_CONTRACTS,
    TemplateNumericalContract,
    reference_fused_transform,
    reference_moe_route_permute,
    reference_multi_stream_residual,
    reference_streaming_topk,
    validate_no_overlapping_alias,
)
from mindie_agent.kernel.jit_session import (
    CandidateCompiler,
    CompiledCandidateArtifact,
    DirectElfCandidateCompiler,
    dry_run_jit_session_plan,
    load_jit_session_plan,
    run_jit_session,
    summarize_jit_latencies,
)
from mindie_agent.kernel.motif_generator import (
    MAX_TRITON_SAFE_BLOCK_SIZE,
    MOTIF_BACKEND_SKU_CAPABILITIES,
    SUPPORTED_MOTIFS,
    ArchTarget,
    MotifKind,
    MotifProjectResult,
    default_backend_for_motif,
    generate_motif_project,
    lookup_motif_capability,
    resolve_arch_target,
    resolve_motif_kind,
    supported_motif_capabilities,
)
from mindie_agent.kernel.target_kit import target_kit_dir
from mindie_agent.kernel.tiling_meta import (
    ConsumerExecutionOutcome,
    SparseSnapshotRegistry,
    TilingV2DispatchResult,
    account_layer_tiling_overhead,
    decode_paged_dynamic_header,
    decode_paged_row_input,
    decode_paged_split_slot,
    decode_per_lane_status_buffer,
    decode_per_lane_status_slot,
    decode_tiling_status_flags,
    dispatch_tiling_v2_step,
    encode_paged_dynamic_header,
    encode_paged_row_input,
    encode_paged_split_slot,
    evaluate_sparse_snapshot_reuse,
    execute_stateful_shadow_commit,
    reduce_lane_status_or,
    reduce_split_kv_partials,
    validate_paired_gather_entries,
)


def evaluate_physics(
    target: PhysicsTarget, scorecard: Mapping[str, object] | RooflineScorecard, *,
    stage_timings_us: Sequence[StageTiming], global_barrier_count: int, total_measured_us: float,
    microkernel: MicrokernelBenchmark | None, schedules: Sequence[ScheduleCandidate],
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT, min_overlap: float = MIN_OVERLAP,
    scope: KernelScope = KernelScope.MEGAKERNEL, has_comm: bool = False,
    unfused_best_us: float | None = None, projected_mega_us: float | None = None,
    min_capture_efficiency: float = MIN_FUSION_CAPTURE_EFFICIENCY,
    linearity_points: Sequence[LinearityPoint] = (),
    min_neighbor_ratio: float = MIN_LINEARITY_NEIGHBOR_RATIO,
    sublayer_kind: SublayerKind | None = None,
    sublayer_dispatches: Sequence[BlockKernelDispatch] = (),
    sublayer_cuts: Sequence[KernelCutSpec] = (),
    split_k_spec: SplitKReductionSpec | None = None,
    region_spec: RegionSpec | None = None,
    observed_kernels: Sequence[ObservedKernelRecord] = (),
    overhead_items: Sequence[OverheadDispatchAccounting] = (),
    core_us: float | None = None,
) -> PhysicsReport:
    """Evaluate every mandatory gate, preserving simultaneous failures for the worker."""
    if (sublayer_kind is None) != (not sublayer_dispatches):
        raise ValueError("sublayer_kind and non-empty sublayer_dispatches must be provided together")
    if sublayer_cuts and sublayer_kind is None:
        raise ValueError("sublayer_cuts requires sublayer_kind and sublayer_dispatches")
    if region_spec is not None and sublayer_kind is None:
        raise ValueError("region_spec launch-budget accounting requires sublayer_kind and sublayer_dispatches")
    if (observed_kernels or overhead_items) and region_spec is None:
        raise ValueError("observed_kernels/overhead_items require region_spec")
    sublayer_dispatch = (
        evaluate_sublayer_dispatch(sublayer_kind, sublayer_dispatches, sublayer_cuts)
        if sublayer_kind is not None else None
    )
    tiling_overhead: TilingOverheadBudgetGate | None = None
    if region_spec is not None and sublayer_kind is not None:
        overhead_report = account_layer_tiling_overhead(
            region_spec,
            sublayer_kind,
            sublayer_dispatches,
            observed_kernels,
            overhead_items,
            core_us=total_measured_us if core_us is None else core_us,
            total_layer_us=total_measured_us,
            cuts=sublayer_cuts,
        )
        tiling_overhead = TilingOverheadBudgetGate(
            code=GateCode.PASS if overhead_report.passed else GateCode.DISPATCH_BUDGET,
            region_id=overhead_report.region_id,
            launch_budget=overhead_report.launch_budget,
            observed_physical_launches=overhead_report.observed_physical_launches,
            core_us=overhead_report.core_us,
            overhead_us=overhead_report.overhead_us,
            total_layer_us=overhead_report.total_layer_us,
            failure_reasons=overhead_report.failure_reasons,
        )
    effective_has_comm = has_comm or (sublayer_dispatch is not None and sublayer_dispatch.has_comm_fused)
    silicon = evaluate_silicon(scorecard, tier=tier, scope=scope, has_comm=effective_has_comm)
    kind = MicrokernelKind.CUBE if silicon.dominant_pipe == "cube" else MicrokernelKind.GATHER
    fusion = None
    if unfused_best_us is not None:
        proj = projected_mega_us if projected_mega_us is not None else silicon.measured_us / silicon.headroom_x
        fusion = evaluate_fusion_capture(
            unfused_best_us, proj, total_measured_us, min_capture_efficiency=min_capture_efficiency,
        )
    linearity = (
        evaluate_linearity(linearity_points, min_neighbor_ratio=min_neighbor_ratio)
        if linearity_points else None
    )
    effective_split_k = split_k_spec
    if effective_split_k is None:
        split_cuts = [cut for cut in sublayer_cuts if cut.justification == "split_k_reduction"]
        if len(split_cuts) == 1:
            effective_split_k = split_cuts[0].to_split_k_spec()
    l_star_us = silicon.measured_us / silicon.headroom_x if silicon.headroom_x > 0.0 else 0.0
    return PhysicsReport(
        target, silicon,
        evaluate_overlap(
            stage_timings_us,
            global_barrier_count,
            total_measured_us,
            min_overlap=min_overlap,
            fused=scope is KernelScope.MEGAKERNEL,
            l_star_us=l_star_us,
            split_k_spec=effective_split_k,
        ),
        evaluate_microkernel(kind, microkernel), evaluate_schedules(schedules),
        fusion_capture=fusion, linearity=linearity, sublayer_dispatch=sublayer_dispatch,
        tiling_overhead=tiling_overhead,
    )


__all__ = (
    "DTYPE_TOLERANCES",
    "DEBUG_TRACE_MAGIC",
    "DEBUG_TRACE_SCHEMA",
    "DEFAULT_DEBUG_TRACE_BUDGET_BYTES",
    "DEFAULT_DEBUG_TRACE_SAMPLE_LIMIT",
    "MAX_TRITON_SAFE_BLOCK_SIZE",
    "MOTIF_BACKEND_SKU_CAPABILITIES",
    "NATIVE_ASSET_FILENAMES",
    "NATIVE_ASSET_MANIFEST",
    "SUPPORTED_MOTIFS",
    "TEMPLATE_NUMERICAL_CONTRACTS",
    "TILING_ABI_V2_LAYOUTS",
    "ActiveLoadBuffer",
    "ArchTarget",
    "CandidateCompiler",
    "CompileDiagnosisReport",
    "CompileDiagnosticFinding",
    "CompiledCandidateArtifact",
    "ConsumerExecutionOutcome",
    "DebugTraceRecord",
    "DebugTraceRecordKind",
    "DebugTraceReport",
    "DebugTraceSourceAudit",
    "DirectElfCandidateCompiler",
    "DualDieProtocolSession",
    "Eligibility",
    "HitLoadCrossCheck",
    "LaunchCount",
    "MotifKind",
    "MotifProjectResult",
    "MultiRankServiceTraceDelta",
    "PeerChannelStateMachine",
    "ProtocolViolationError",
    "SparseSnapshotRegistry",
    "TemplateNumericalContract",
    "TilingOverheadBudgetGate",
    "TilingV2DispatchResult",
    "account_layer_tiling_overhead",
    "align_up",
    "audit_debug_trace_source",
    "build_handshake_offers_from_route",
    "byte_range",
    "check_capacity",
    "check_regions",
    "check_sync",
    "comm_dtype_spec",
    "compute_causal_overlap",
    "compute_deepep_record_bytes",
    "compute_deepep_sqes_and_wqebbs",
    "compute_route_conservation",
    "count_launches",
    "debug_trace_build_request",
    "debug_trace_shared_lib_request",
    "decode_paged_dynamic_header",
    "decode_paged_row_input",
    "decode_paged_split_slot",
    "decode_per_lane_status_buffer",
    "decode_per_lane_status_slot",
    "decode_tiling_status_flags",
    "default_backend_for_motif",
    "derive_physical_symbol",
    "derive_variant_digest",
    "diagnose_compile_log",
    "diagnose_compile_log_file",
    "dispatch_tiling_v2_step",
    "dry_run_comm_fusion_plan",
    "dry_run_jit_session_plan",
    "eligibility",
    "encode_debug_trace_binary",
    "encode_paged_dynamic_header",
    "encode_paged_row_input",
    "encode_paged_split_slot",
    "evaluate_fusion_capture",
    "evaluate_linearity",
    "evaluate_physics",
    "evaluate_sanitizer_gate",
    "evaluate_silicon_decoupled",
    "evaluate_sparse_snapshot_reuse",
    "evaluate_stage_progression",
    "evaluate_stride_diagnostic",
    "evaluate_sublayer_dispatch",
    "evaluate_universal_bench",
    "execute_stateful_shadow_commit",
    "extract_multi_rank_service_trace_delta",
    "extract_service_trace_delta",
    "generate_motif_project",
    "inspect_debug_trace_artifact",
    "interval_intersection_length",
    "interval_union_length",
    "load_jit_session_plan",
    "lookup_motif_capability",
    "merge_intervals",
    "minimal_dedup_counterexample_plans",
    "parse_debug_trace_binary",
    "parse_debug_trace_json",
    "parse_debug_trace_text",
    "parse_physical_symbol",
    "physical_symbol_for_variant",
    "probe_software_availability",
    "probe_target_environment",
    "reduce_lane_status_or",
    "reduce_split_kv_partials",
    "reference_fused_transform",
    "reference_moe_route_permute",
    "reference_multi_stream_residual",
    "reference_streaming_topk",
    "require_backend_available",
    "resolve_arch_target",
    "resolve_build_purpose",
    "resolve_fabric_capability_matrix",
    "resolve_motif_kind",
    "reverse_attribute_tasks",
    "run_jit_session",
    "static_fabric_capabilities",
    "summarize_jit_latencies",
    "summarize_slowest_rank_latencies",
    "supported_motif_capabilities",
    "target_kit_dir",
    "validate_no_overlapping_alias",
    "validate_paired_gather_entries",
    "validate_physical_symbol_elf",
    "validate_sku_build_flags",
    "verdicts",
    "verify_hit_receipt_against_device_loads",
    "verify_jit_run",
    "verify_prelaunch_handshake",
)


def byte_range(index: int, stride: int, width: int, allocation: int, *, base: int = 0) -> tuple[int, int]:
    """Return [start, end). Check the whole multiply-add before any narrowing."""
    if any(type(v) is not int or not 0 <= v <= UINT64_MAX for v in (index, stride, width, allocation, base)):
        raise ValueError("byte range requires unsigned 64-bit operands")
    start = base + index * stride
    if not width or start + width > allocation:
        raise ValueError("last reachable byte outside allocation or uint64 range")
    return start, start + width


def _allocation(buffer: Buffer, bank: int) -> Allocation:
    payload = buffer.size + buffer.tail_bytes
    alignment = -payload % buffer.alignment
    stride = payload + alignment + buffer.bank_padding
    rounding = -stride % max(bank, buffer.alignment)
    return Allocation(buffer, alignment, rounding, (stride + rounding) * buffer.copies)


def check_capacity(buffers: Sequence[Buffer], capacities: Sequence[Capacity]) -> tuple[Peak, ...]:
    """Peak per arena. Compiler options never remove a declared reservation."""
    if len({c.memory for c in capacities}) != len(capacities):
        raise ValueError("duplicate capacity")
    if {b.memory for b in buffers} - {c.memory for c in capacities}:
        raise ValueError("missing capacity for live storage")
    if len({b.name for b in buffers}) != len(buffers):
        raise ValueError("duplicate buffer")
    peaks = []
    for cap in capacities:
        fixed = cap.compiler_reserve + cap.simd_stack + cap.simt_stack + cap.scratch
        if fixed > UINT64_MAX:
            raise ValueError("uint64 capacity overflow")
        peak = Peak(cap, 0, (), fixed)
        costs = [_allocation(b, cap.bank_granularity) for b in buffers if b.memory is cap.memory]
        for time in sorted({item.buffer.first for item in costs}):
            live = tuple(item for item in costs if item.buffer.first <= time < item.buffer.release)
            required = fixed + sum(item.total for item in live)
            if required > UINT64_MAX:
                raise ValueError("uint64 capacity overflow")
            if required > peak.required:
                peak = Peak(cap, time, live, required)
        peaks.append(peak)
    return tuple(peaks)


def check_sync(uses: Sequence[SyncUse]) -> None:
    """Distinct pools. Reuse is valid only after every consumer has released."""
    release: dict[tuple[SyncKind, int], int] = {}
    for use in sorted(uses, key=lambda u: u.first):
        key = use.kind, use.index
        if key in release and use.first < release[key]:
            raise ValueError(f"{use.kind} {use.index} reused while live")
        release[key] = use.release


def check_regions(plan: ExpectedStepPlan, specs: Sequence[RegionSpec]) -> int:
    """Validate a frozen step partition and return the planned device launch ceiling."""
    if not specs or len(plan.regions) != len(specs) or set(plan.regions) != {s.expected for s in specs}:
        raise ValueError("regions must cover the declared step exactly")
    seen: set[tuple[int, int, str]] = set()
    ids = set()
    for spec in specs:
        region = spec.expected
        key = spec.role, spec.phase, region.layer, region.region_id
        if key in ids or plan.phase != spec.phase:
            raise ValueError("duplicate region or mismatched phase")
        ids.add(key)
        for op in region.op_ids:
            owner = region.stage, region.layer, op
            if owner in seen:
                raise ValueError("nested or double-counted operation")
            seen.add(owner)
    return sum(s.launch_budget for s in specs)


@dataclass(frozen=True, slots=True)
class Eligibility:
    implementation: str
    supported: bool
    reason: str


def eligibility(
    region: RegionSpec,
    variant: VariantSpec,
    artifact: BuildArtifact,
    step: StepBinding,
    graph: GraphBinding,
    capacities: Sequence[Capacity],
    resident_layouts: tuple[str, ...],
    *,
    active_graph_generation: int,
    concurrent_slot: int,
) -> Eligibility:
    """Resolve before any state write. A missing baseline layout cannot hot-fallback."""
    selector = graph.selector
    if selector.baseline_layout not in resident_layouts:
        raise ValueError("baseline layout unavailable for hot fallback")
    if tuple(op for part in variant.split for op in part) != region.expected.op_ids:
        raise ValueError("split must preserve every region operation in order")
    if len(variant.entries) > region.launch_budget:
        raise ValueError("region launch budget exceeded")
    if set(variant.entries) != set(artifact.entries) or variant.abi != artifact.abi:
        raise ValueError("implementation differs from compiled entries or ABI")
    views = {v.port: (v.access, v.dtype, v.layout) for v in step.views}
    if views != {p.name: (p.access, p.dtype, p.layout) for p in region.ports}:
        raise ValueError("port dtype, layout or permissions differ")
    if {s.pool for s in step.state if s.commit_at is not None} != {e.port for e in region.effects}:
        raise ValueError("state write set differs from region")
    permissions = {p.name: p.access for p in region.ports}
    if any(s.pool not in permissions or permissions[s.pool] not in (s.access, Access.READ_WRITE)
           for s in step.state):
        raise ValueError("state pool or access differs from port")
    ops = region.expected.op_ids
    commits = {e.port: ops.index(e.op_id) for e in region.effects}
    for state in step.state:
        if state.read_at is not None and state.read_at >= len(ops):
            raise ValueError("state read outside region boundary")
        if state.commit_at is not None and state.commit_at != commits[state.pool]:
            raise ValueError("state commit differs from region boundary")
    check_sync(variant.sync)
    peaks = check_capacity(variant.buffers, capacities)
    if {p.capacity.memory for p in peaks} != set(Memory):
        raise ValueError("all five memory capacities must be declared")
    if selector.select(step.P) != variant.name:
        return Eligibility(selector.baseline, False, "outside selected bucket")
    if variant.capability is not Capability.SUPPORTED:
        return Eligibility(selector.baseline, False, variant.capability.value)
    if artifact.mode is not BuildMode.RELEASE or artifact.purpose is not BuildPurpose.RELEASE:
        return Eligibility(
            selector.baseline,
            False,
            f"non-release build purpose ({artifact.purpose.value}) cannot enter serving selector",
        )
    if any(not peak.fits for peak in peaks):
        return Eligibility(selector.baseline, False, "capacity exceeded")
    if (graph.role, graph.phase, graph.bucket, graph.artifact_sha256, graph.graph_generation, graph.concurrent_slot) != (
        region.role, region.phase, step.P, artifact.artifact_sha256, active_graph_generation, concurrent_slot,
    ) or dict(graph.address_generations) != {v.port: v.address_generation for v in step.views}:
        return Eligibility(selector.baseline, False, "stale graph binding")
    transformed = {t.dst_layout for t in variant.transforms}
    if (graph.weight_layout not in resident_layouts or not transformed.issubset(resident_layouts)
            or (transformed and graph.weight_layout not in transformed)):
        return Eligibility(selector.baseline, False, "weight layout unavailable")
    return Eligibility(variant.name, True, "eligible")


@dataclass(frozen=True, slots=True)
class LaunchCount:
    spec: RegionSpec
    status: MatchStatus
    launches: int | None


def count_launches(spec: RegionSpec, observed: Sequence[ObservedKernelRecord]) -> LaunchCount:
    """Count every physical call. Only collapse an unambiguous split MIX pair."""
    parts: dict[tuple[str, int, int, int, int, str], list[str]] = defaultdict(list)
    launches = 0
    for row in observed:
        if row.region_id != spec.expected.region_id:
            raise ValueError("launch attributed to another region")
        if row.core_type in ("AIC", "AIV") and row.parent_edge_id:
            if not row.capture_window_id or min(row.device_id, row.stream_id, row.task_id, row.event_gen) < 0:
                return LaunchCount(spec, MatchStatus.AMBIGUOUS, None)
            key = (row.capture_window_id, row.device_id, row.stream_id, row.task_id, row.event_gen, row.parent_edge_id)
            parts[key].append(row.core_type)
        else:
            launches += 1
    for pair in parts.values():
        if sorted(pair) != ["AIC", "AIV"]:
            return LaunchCount(spec, MatchStatus.AMBIGUOUS, None)
        launches += 1
    if not launches:
        return LaunchCount(spec, MatchStatus.MISSING, None)
    return LaunchCount(spec, MatchStatus.EXCESS if launches > spec.launch_budget else MatchStatus.MATCHED, launches)


def verdicts(
    planned: Sequence[Capability],
    outcomes: Sequence[MatchStatus],
    *,
    performance: Verdict = Verdict.UNCOLLECTED,
    quality: Verdict = Verdict.UNCOLLECTED,
    physics: Sequence[PhysicsReport] = (),
) -> Verdicts:
    """One row per predeclared region/bucket, including explicitly unsupported ones."""
    if not planned or len(planned) != len(outcomes):
        raise ValueError("a result is required for every planned region")
    supported = [outcome for cap, outcome in zip(planned, outcomes, strict=True) if cap is Capability.SUPPORTED]
    counts = CoverageDenominators(len(supported), supported.count(MatchStatus.MATCHED), len(planned))
    if any(cap is not Capability.SUPPORTED and result is not MatchStatus.FALLBACK
           for cap, result in zip(planned, outcomes, strict=True)):
        raise ValueError("unsupported buckets require explicit baseline fallback")
    if not supported:
        structure = Verdict.UNCOLLECTED
    elif counts.executed_as_planned == len(supported):
        structure = Verdict.PASS
    elif set(supported) <= {MatchStatus.MATCHED, MatchStatus.UNCOLLECTED, MatchStatus.TOOL_UNAVAILABLE}:
        structure = Verdict.TOOL_UNAVAILABLE if MatchStatus.TOOL_UNAVAILABLE in supported else Verdict.UNCOLLECTED
    else:
        structure = Verdict.FAIL
    if performance is Verdict.PASS and (
        not supported or len(physics) != len(supported)
        or len({r.target for r in physics}) != len(supported) or any(r.failures for r in physics)
    ):
        performance = Verdict.FAIL
    return Verdicts(structure, performance, quality, counts)
