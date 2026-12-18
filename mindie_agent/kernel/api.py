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
    UINT64_MAX,
    Access,
    Allocation,
    BlockKernelDispatch,
    Buffer,
    BuildArtifact,
    BuildMode,
    Capability,
    Capacity,
    CoverageDenominators,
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
    VariantSpec,
    Verdict,
    Verdicts,
)
from mindie_agent.contracts.reconciliation import ExpectedStepPlan, ObservedKernelRecord
from mindie_agent.kernel.diagnostics import (
    BiuPipeMetrics,
    BiuPipeSummary,
    CycleSpanSummary,
    FaultDiagnosisReport,
    FaultPcRecord,
    OptimizationHint,
    PcSourceMapper,
    PhaseCycleStats,
    PipeAblationReport,
    PipeAblationSample,
    PipeMarginalCost,
    SymbolizedFault,
    SymbolizedFrame,
    analyze_cycle_ring_records,
    analyze_cycle_spans,
    analyze_pipe_ablation,
    diagnose_fault_log,
    extract_fault_pcs,
    parse_biu_perf_db,
    symbolize_device_fault,
    symbolize_pcs,
)
from mindie_agent.kernel.evaluate import (
    MIN_FUSION_CAPTURE_EFFICIENCY,
    MIN_LINEARITY_NEIGHBOR_RATIO,
    MIN_OVERLAP,
    RooflineScorecard,
    evaluate_fusion_capture,
    evaluate_linearity,
    evaluate_microkernel,
    evaluate_overlap,
    evaluate_schedules,
    evaluate_silicon,
    evaluate_silicon_decoupled,
    evaluate_stride_diagnostic,
    evaluate_sublayer_dispatch,
    evaluate_universal_bench,
)
from mindie_agent.kernel.motif_generator import (
    MAX_TRITON_SAFE_BLOCK_SIZE,
    SUPPORTED_MOTIFS,
    ArchTarget,
    MotifKind,
    MotifProjectResult,
    generate_motif_project,
    resolve_arch_target,
    resolve_motif_kind,
)
from mindie_agent.kernel.target_kit import target_kit_dir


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
) -> PhysicsReport:
    """Evaluate every mandatory gate, preserving simultaneous failures for the worker."""
    if (sublayer_kind is None) != (not sublayer_dispatches):
        raise ValueError("sublayer_kind and non-empty sublayer_dispatches must be provided together")
    if sublayer_cuts and sublayer_kind is None:
        raise ValueError("sublayer_cuts requires sublayer_kind and sublayer_dispatches")
    sublayer_dispatch = (
        evaluate_sublayer_dispatch(sublayer_kind, sublayer_dispatches, sublayer_cuts)
        if sublayer_kind is not None else None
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
    )


__all__ = (
    "MAX_TRITON_SAFE_BLOCK_SIZE",
    "SUPPORTED_MOTIFS",
    "ArchTarget",
    "BiuPipeMetrics",
    "BiuPipeSummary",
    "CycleSpanSummary",
    "Eligibility",
    "FaultDiagnosisReport",
    "FaultPcRecord",
    "LaunchCount",
    "MotifKind",
    "MotifProjectResult",
    "OptimizationHint",
    "PcSourceMapper",
    "PhaseCycleStats",
    "PipeAblationReport",
    "PipeAblationSample",
    "PipeMarginalCost",
    "SymbolizedFault",
    "SymbolizedFrame",
    "analyze_cycle_ring_records",
    "analyze_cycle_spans",
    "analyze_pipe_ablation",
    "byte_range",
    "check_capacity",
    "check_regions",
    "check_sync",
    "count_launches",
    "diagnose_fault_log",
    "eligibility",
    "evaluate_fusion_capture",
    "evaluate_linearity",
    "evaluate_physics",
    "evaluate_silicon_decoupled",
    "evaluate_stride_diagnostic",
    "evaluate_sublayer_dispatch",
    "evaluate_universal_bench",
    "extract_fault_pcs",
    "generate_motif_project",
    "parse_biu_perf_db",
    "resolve_arch_target",
    "resolve_motif_kind",
    "symbolize_device_fault",
    "symbolize_pcs",
    "target_kit_dir",
    "verdicts",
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
    if artifact.mode is not BuildMode.RELEASE or any(not peak.fits for peak in peaks):
        return Eligibility(selector.baseline, False, "instrumented build or capacity exceeded")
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
