# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real modeling/decision attribution and hard/conditional bound screening for ``sim.agent``.

[Role] Connect ``sim.agent.analyze()`` and ``sim.agent.compare()`` directly to
  ``sim.modeling.report_builder`` and ``sim.modeling.decision.screen_regions`` so
  bottleneck attribution, hard physical lower bounds (``L_hard``), and conditional
  fixed-environment bounds (``L_cond``) come from recorded real-Engine executions.
[Invariants] Strictly L7 read-only consumer of L5 ``sim.modeling``. Missing or
  unmatched scopes never fabricate a lower bound.
[Timeouts & Locks] Pure in-memory Engine trace capture and LP bound evaluation.
[Side-Effect Policy] Read-only over plans; releases Engine instances via
  ``record_plan_execution``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.explain import KernelTraceEntry
from mindie_agent.sim.ir.bindings import DieMicroarchSpec, ModelingError, OccurrenceKey
from mindie_agent.sim.ir.decision_contracts import CandidateDecision, DecisionCandidate
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    ReceiptScope,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.modeling import ModelingReplay
from mindie_agent.sim.modeling.attribution import critical_by_occurrence
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.decision import screen_regions
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution

OpPhysicsDiagnosis = Literal["near_floor", "underutilized_pipe", "overhead_bound"]
FusionHandoffRoute = Literal["ub_tiled", "l0c_to_ub_direct", "ub_to_l1", "gm_only"]

NEAR_FLOOR_RATIO_CEILING: Final[float] = 1.25
NEAR_FLOOR_UTIL_THRESHOLD: Final[float] = 0.80
DEFAULT_OPPORTUNITY_TRIALS: Final[int] = 16
DOUBLE_BUFFER_SLOT_COUNT: Final[int] = 2
GM_ROUNDTRIP_MULTIPLIER: Final[int] = 2
CRITICAL_PIPE_TOP_LIMIT: Final[int] = 5
TRACK_TARGET_LIMIT: Final[int] = 5
HEAVY_WRITE_SHARE_THRESHOLD: Final[float] = 0.40
_NS_PER_US_SCALE: Final[float] = 1000.0
_BYTES_PER_US_PER_GBPS: Final[float] = 1000.0
_PERCENT_MULTIPLIER: Final[float] = 100.0
_OVERHEAD_BOUND_TYPES: Final[frozenset[str]] = frozenset({"launch", "aicpu", "overlap_wait", "zero_work"})
_NEAR_FLOOR_HEAVY_WRITE_HINT: Final[str] = (
    "near_floor standalone with heavy hbm_write: skip isolated micro-tweaks; "
    "fuse consumer via FusionBoundaries to eliminate GM write-back"
)

_ACTION_HINT_BY_DIAGNOSIS: Final[MappingProxyType[OpPhysicsDiagnosis, str]] = MappingProxyType({
    "near_floor": "near_floor: reduce bytes via quant or cross-op fusion rather than isolated micro-tweaks",
    "underutilized_pipe": "underutilized_pipe: diagnose tiling, double-buffering, core occupancy, or CV overlap before pruning",
    "overhead_bound": "overhead_bound: fuse launches, expand graph capture, or move AICPU ops to AIV/CCU",
})

_REGION_FAMILIES: Final[MappingProxyType[str, str]] = MappingProxyType({
    "attention": "attention",
    "mla": "attention",
    "linear_attention": "attention",
    "rotary": "attention",
    "cache_store": "attention",
    "sparse_indexer": "attention",
    "moe_dispatch": "moe",
    "moe_combine": "moe",
    "moe_routing": "moe",
    "grouped_gemm": "moe",
    "allreduce": "comm",
    "allgather": "comm",
    "reducescatter": "comm",
    "alltoall": "comm",
    "pp_p2p": "comm",
    "rmsnorm": "norm",
    "add_rmsnorm": "norm",
    "add": "norm",
    "swiglu": "ffn",
    "embedding": "embedding_lm_head",
})


@dataclass(frozen=True, slots=True)
class OpPhysicsSummary:
    """Per-operator-family roofline utilization, hardware pipes, and pruning diagnosis."""

    family: str
    symbol: str
    core_type: str
    calls: int
    duration_us: float
    share_pct: float
    l_star_us: float
    gap_us: float
    floor_ratio: float
    mfu: float
    mbu: float
    vec_mfu: float
    link_util: float
    roofline_efficiency: float
    cv_overlap_ratio: float
    hbm_total_bytes: int
    bound_types: tuple[str, ...]
    dominant_bound: str
    diagnosis: OpPhysicsDiagnosis
    action_hint: str
    critical_pipes_us: tuple[tuple[str, float], ...] = ()
    hbm_write_share: float = 0.0


@dataclass(frozen=True, slots=True)
class FusionBoundarySummary:
    """Factual inter-kernel GM-bounce boundary and tiled on-chip SRAM feasibility."""

    producer_family: str
    producer_symbol: str
    consumer_family: str
    consumer_symbol: str
    edge_count: int
    intermediate_bytes_per_call: int
    total_gm_bounce_bytes: int
    handoff_route: FusionHandoffRoute
    per_core_tile_bytes: int
    ub_budget_bytes: int
    l1_budget_bytes: int
    double_buffer_tile_fits: bool
    collective_crossed: bool = False
    blocking_reasons: tuple[str, ...] = ()
    est_gm_floor_us: float = 0.0
    gm_floor_share_pct: float = 0.0


@dataclass(frozen=True, slots=True)
class OptimizationTrackItem:
    """One physics-grounded candidate target in the fast-win or deep-fusion track."""

    track: Literal["fast_track", "deep_fusion_track"]
    target: str
    basis: Literal["op_gap", "replayed_opt", "replayed_fusion", "gm_boundary", "heavy_write_op"]
    headroom_us: float
    detail: str


@dataclass(frozen=True, slots=True)
class DualTrackRecommendations:
    """Simultaneous fast-win and deep-fusion/MegaKernel directions derived from sim physics."""

    fast_track: tuple[OptimizationTrackItem, ...] = ()
    deep_fusion_track: tuple[OptimizationTrackItem, ...] = ()


@dataclass(frozen=True, slots=True)
class ObservedOpFloorDelta:
    """Observed trace duration compared against modeled hardware floor per matched operator."""

    symbol: str
    family: str
    obs_calls: int
    obs_total_us: float
    sim_total_us: float
    floor_scaled_us: float
    obs_vs_floor_ratio: float
    bound_type: str
    diagnosis: OpPhysicsDiagnosis
    action_hint: str


@dataclass(frozen=True, slots=True)
class StepPhysicsProfile:
    """Combined per-op physics, MegaKernel GM boundaries, and optional modeling report."""

    op_physics: tuple[OpPhysicsSummary, ...]
    fusion_boundaries: tuple[FusionBoundarySummary, ...]
    modeling_report: ModelingReport | None = None
    observed_op_deltas: tuple[ObservedOpFloorDelta, ...] = ()
    optimization_tracks: DualTrackRecommendations | None = None


@dataclass(frozen=True, slots=True)
class StepDecisionAnalysis:
    """Real modeling report plus hard/conditional lower bounds and region screens."""

    modeling_report: ModelingReport
    execution: ModelingExecution
    hard_lower_bound_ns: int
    conditional_lower_bound_ns: int
    region_decisions: tuple[CandidateDecision, ...]


def _classify_op_diagnosis(
    *,
    dominant_bound: str,
    duration_us: float,
    l_star_us: float,
    mfu: float,
    mbu: float,
    vec_mfu: float,
    link_util: float,
    roofline_efficiency: float,
) -> OpPhysicsDiagnosis:
    if dominant_bound in _OVERHEAD_BOUND_TYPES or l_star_us <= 0.0:
        return "overhead_bound"
    floor_ratio = duration_us / l_star_us
    peak_util = max(mfu, mbu, vec_mfu, link_util, roofline_efficiency)
    if floor_ratio <= NEAR_FLOOR_RATIO_CEILING or peak_util >= NEAR_FLOOR_UTIL_THRESHOLD:
        return "near_floor"
    return "underutilized_pipe"


def _normalize_op_token(raw: str) -> str:
    tail = raw.strip().rsplit(".", 1)[-1].lower()
    return "".join(ch for ch in tail if ch.isalnum())


def _op_physics_sort_key(item: OpPhysicsSummary) -> tuple[float, str, str]:
    return (-item.duration_us, item.family, item.symbol)


def _fusion_boundary_sort_key(item: FusionBoundarySummary) -> tuple[int, str, str]:
    return (-item.total_gm_bounce_bytes, item.producer_family, item.consumer_family)


def _observed_delta_sort_key(item: ObservedOpFloorDelta) -> tuple[float, str]:
    return (-item.obs_total_us, item.symbol)


def _pipe_sort_key(item: tuple[str, float]) -> tuple[float, str]:
    return (-item[1], item[0])


def build_op_physics_summaries(
    receipt: EvaluatedOriginReceipt,
    *,
    execution: ModelingExecution | None = None,
) -> tuple[OpPhysicsSummary, ...]:
    """Aggregate per-kernel MFU/MBU/floor/pipes from an ``EvaluatedOriginReceipt``."""
    kernels = receipt.kernels
    if not kernels:
        return ()
    total_dur_us = sum(k.duration_us for k in kernels)
    pipes_by_occ: dict[OccurrenceKey, tuple[tuple[str, float], ...]] = {}
    if execution is not None:
        for row in critical_by_occurrence(execution):
            if row.occurrence.present:
                pipes_by_occ[row.occurrence.value] = tuple(
                    (b.value, ns / _NS_PER_US_SCALE) for b, ns in row.by_resource_ns if ns > 0
                )

    grouped: dict[tuple[str, str], list[EvaluatedKernelReceipt]] = defaultdict(list)
    for k in kernels:
        sym = k.aclnn_symbol or k.implementation_id or k.family
        grouped[(k.family, sym)].append(k)

    summaries: list[OpPhysicsSummary] = []
    for (family, symbol), items in grouped.items():
        dur_us = sum(k.duration_us for k in items)
        l_star_us = sum(k.l_star_us for k in items)
        gap_us = sum(k.gap_vs_l_star_us for k in items)
        weight = dur_us if dur_us > 0.0 else float(len(items))
        mfu = sum(k.mfu * (k.duration_us if dur_us > 0.0 else 1.0) for k in items) / weight
        mbu = sum(k.mbu * (k.duration_us if dur_us > 0.0 else 1.0) for k in items) / weight
        vec_mfu = sum(k.vec_mfu * (k.duration_us if dur_us > 0.0 else 1.0) for k in items) / weight
        link_util = sum(k.link_util * (k.duration_us if dur_us > 0.0 else 1.0) for k in items) / weight
        roof_eff = sum(k.roofline_efficiency * (k.duration_us if dur_us > 0.0 else 1.0) for k in items) / weight
        cv_overlap = sum(k.cv_overlap_ratio * (k.duration_us if dur_us > 0.0 else 1.0) for k in items) / weight
        hbm_bytes = sum(k.hbm_total_bytes for k in items)
        hbm_write_bytes = sum(k.hbm_write_bytes for k in items)
        hbm_write_share = (hbm_write_bytes / hbm_bytes) if hbm_bytes > 0 else 0.0

        bound_weights: defaultdict[str, float] = defaultdict(float)
        core_weights: defaultdict[str, float] = defaultdict(float)
        pipe_totals: defaultdict[str, float] = defaultdict(float)
        for k in items:
            w = k.duration_us if k.duration_us > 0.0 else 1.0
            bound_weights[k.bound_type] += w
            core_weights[k.core_type] += w
            if k.occurrence_key in pipes_by_occ:
                for pipe_name, pipe_us in pipes_by_occ[k.occurrence_key]:
                    pipe_totals[pipe_name] += pipe_us

        dominant_bound = min(bound_weights.items(), key=_pipe_sort_key)[0] if bound_weights else "zero_work"
        core_type = min(core_weights.items(), key=_pipe_sort_key)[0] if core_weights else "AIV"
        floor_ratio = (dur_us / l_star_us) if l_star_us > 0.0 else 0.0
        diagnosis = _classify_op_diagnosis(
            dominant_bound=dominant_bound,
            duration_us=dur_us,
            l_star_us=l_star_us,
            mfu=mfu,
            mbu=mbu,
            vec_mfu=vec_mfu,
            link_util=link_util,
            roofline_efficiency=roof_eff,
        )
        ranked_pipes = tuple(sorted(pipe_totals.items(), key=_pipe_sort_key)[:CRITICAL_PIPE_TOP_LIMIT])
        share_pct = (dur_us * _PERCENT_MULTIPLIER / total_dur_us) if total_dur_us > 0.0 else 0.0
        heavy_write_pipe = bool(ranked_pipes and ranked_pipes[0][0] == "hbm_write")
        action_hint = (
            _NEAR_FLOOR_HEAVY_WRITE_HINT
            if diagnosis == "near_floor" and (hbm_write_share >= HEAVY_WRITE_SHARE_THRESHOLD or heavy_write_pipe)
            else _ACTION_HINT_BY_DIAGNOSIS[diagnosis]
        )
        summaries.append(
            OpPhysicsSummary(
                family=family,
                symbol=symbol,
                core_type=core_type,
                calls=len(items),
                duration_us=dur_us,
                share_pct=share_pct,
                l_star_us=l_star_us,
                gap_us=gap_us,
                floor_ratio=floor_ratio,
                mfu=mfu,
                mbu=mbu,
                vec_mfu=vec_mfu,
                link_util=link_util,
                roofline_efficiency=roof_eff,
                cv_overlap_ratio=cv_overlap,
                hbm_total_bytes=hbm_bytes,
                bound_types=tuple(sorted(bound_weights)),
                dominant_bound=dominant_bound,
                diagnosis=diagnosis,
                action_hint=action_hint,
                critical_pipes_us=ranked_pipes,
                hbm_write_share=hbm_write_share,
            )
        )
    return tuple(sorted(summaries, key=_op_physics_sort_key))


def _resolve_fusion_route(
    writer_core: str,
    reader_core: str,
    arch: DieMicroarchSpec,
) -> tuple[FusionHandoffRoute, int, int, tuple[str, ...]]:
    aiv_cores = max(1, arch.aiv_count)
    aic_cores = max(1, arch.aic_count)
    if writer_core == "AIV" and reader_core == "AIV":
        return "ub_tiled", arch.ub_bytes, aiv_cores, ()
    if writer_core in {"AIC", "MIX"} and reader_core in {"AIV", "MIX"}:
        if arch.has_l0c_to_ub:
            return "l0c_to_ub_direct", arch.ub_bytes, aiv_cores, ()
        return "gm_only", arch.ub_bytes, aiv_cores, ("l0c_to_ub_unsupported_on_sku",)
    if writer_core == "AIV" and reader_core in {"AIC", "MIX"}:
        if arch.has_ub_to_l1:
            return "ub_to_l1", arch.l1_bytes, aic_cores, ()
        return "gm_only", arch.l1_bytes, aic_cores, ("ub_to_l1_unsupported_on_sku",)
    return "gm_only", arch.l1_bytes, aic_cores, ("cube_to_cube_requires_l1_or_gm_staging",)


def build_fusion_boundaries(
    plan: PhysicalKernelPlan,
    receipt: EvaluatedOriginReceipt,
) -> tuple[FusionBoundarySummary, ...]:
    """Identify adjacent inter-kernel GM-bounce boundaries and tiled SRAM feasibility."""
    if not plan.hardware_env.microarch.present:
        return ()
    arch = plan.hardware_env.microarch.value
    by_occ: dict[OccurrenceKey, EvaluatedKernelReceipt] = {k.occurrence_key: k for k in receipt.kernels}
    grouped: dict[
        tuple[str, str, str, str, FusionHandoffRoute],
        list[tuple[int, int, bool, tuple[str, ...]]],
    ] = defaultdict(list)

    for _, rank_ops in plan.kernels_by_rank:
        for writer, reader in zip(rank_ops, rank_ops[1:], strict=False):
            w_occ, r_occ = writer.occurrence_key, reader.occurrence_key
            if (
                w_occ[0] != r_occ[0]
                or w_occ[1] != r_occ[1]
                or w_occ[2] != r_occ[2]
                or writer.stream_id != reader.stream_id
                or writer.hccl_group.present
                or reader.hccl_group.present
                or w_occ[3] not in reader.data_deps
            ):
                continue
            inter_bytes = sum(
                port.physical_bytes
                for port in reader.input_ports
                if port.producer_op_id == w_occ[3] and port.physical_bytes > 0
            )
            if inter_bytes <= 0:
                continue
            if w_occ not in by_occ or r_occ not in by_occ:
                raise ValueError(f"missing_fusion_receipt:{w_occ}:{r_occ}")
            w_core, r_core = by_occ[w_occ].core_type, by_occ[r_occ].core_type
            if w_core in {"HCCL", "AICPU", "LAUNCH"} or r_core in {"HCCL", "AICPU", "LAUNCH"}:
                continue
            route, sram_budget, active_cores, route_blocks = _resolve_fusion_route(w_core, r_core, arch)
            tile_bytes = ceil(inter_bytes / active_cores)
            fits = route != "gm_only" and (DOUBLE_BUFFER_SLOT_COUNT * tile_bytes <= sram_budget)
            reasons = list(route_blocks)
            if route != "gm_only" and not fits:
                reasons.append("requires_row_tiling_for_double_buffer_sram")
            w_sym = writer.abi_binding.aclnn_symbol or writer.abi_binding.implementation_id or writer.family
            r_sym = reader.abi_binding.aclnn_symbol or reader.abi_binding.implementation_id or reader.family
            grouped[(writer.family, w_sym, reader.family, r_sym, route)].append(
                (inter_bytes, tile_bytes, fits, tuple(reasons))
            )

    boundaries: list[FusionBoundarySummary] = []
    hbm_peak_gbps = plan.hardware_env.hbm_peak_gbps
    step_span_us = receipt.summary.step_span_us
    for (p_fam, p_sym, c_fam, c_sym, route), entries in grouped.items():
        count = len(entries)
        total_inter = sum(e[0] for e in entries)
        avg_inter = round(total_inter / count)
        max_tile = max(e[1] for e in entries)
        all_fit = all(e[2] for e in entries)
        blocking = tuple(sorted({reason for e in entries for reason in e[3]}))
        gm_bounce = total_inter * GM_ROUNDTRIP_MULTIPLIER
        est_gm_us = (gm_bounce / (hbm_peak_gbps * _BYTES_PER_US_PER_GBPS)) if hbm_peak_gbps > 0.0 else 0.0
        gm_share = (est_gm_us * _PERCENT_MULTIPLIER / step_span_us) if step_span_us > 0.0 else 0.0
        boundaries.append(
            FusionBoundarySummary(
                producer_family=p_fam,
                producer_symbol=p_sym,
                consumer_family=c_fam,
                consumer_symbol=c_sym,
                edge_count=count,
                intermediate_bytes_per_call=avg_inter,
                total_gm_bounce_bytes=gm_bounce,
                handoff_route=route,
                per_core_tile_bytes=max_tile,
                ub_budget_bytes=arch.ub_bytes,
                l1_budget_bytes=arch.l1_bytes,
                double_buffer_tile_fits=all_fit,
                collective_crossed=False,
                blocking_reasons=blocking,
                est_gm_floor_us=est_gm_us,
                gm_floor_share_pct=gm_share,
            )
        )
    return tuple(sorted(boundaries, key=_fusion_boundary_sort_key))


def _gap_sort_key(item: OpPhysicsSummary) -> tuple[float, str]:
    return (-item.gap_us, item.family)


def build_dual_track_recommendations(
    op_physics: Sequence[OpPhysicsSummary],
    fusion_boundaries: Sequence[FusionBoundarySummary],
    modeling_report: ModelingReport | None = None,
) -> DualTrackRecommendations:
    """Synthesize parallel fast-win and deep-fusion tracks from measured sim physics."""
    fast_items: list[OptimizationTrackItem] = []
    if modeling_report is not None:
        for opt in modeling_report.optimization_opportunities[:TRACK_TARGET_LIMIT]:
            fast_items.append(
                OptimizationTrackItem(
                    track="fast_track",
                    target=f"{opt.kind.value}/{opt.intervention}",
                    basis="replayed_opt",
                    headroom_us=opt.delta_ms * _NS_PER_US_SCALE,
                    detail=f"replayed {len(opt.kernel_ids)} ops (delta=-{opt.delta_ms:.4f}ms)",
                )
            )
    underutilized = sorted(
        (op for op in op_physics if op.diagnosis in {"underutilized_pipe", "overhead_bound"} and op.gap_us > 0.0),
        key=_gap_sort_key,
    )
    for op in underutilized:
        if len(fast_items) >= TRACK_TARGET_LIMIT:
            break
        fast_items.append(
            OptimizationTrackItem(
                track="fast_track",
                target=f"{op.family}({op.symbol})",
                basis="op_gap",
                headroom_us=op.gap_us,
                detail=(
                    f"gap={op.gap_us / _NS_PER_US_SCALE:.3f}ms ({op.floor_ratio:.2f}x floor) "
                    f"bound={op.dominant_bound} [{op.diagnosis}]"
                ),
            )
        )

    deep_items: list[OptimizationTrackItem] = []
    if modeling_report is not None:
        for fu in modeling_report.fusion_opportunities[:TRACK_TARGET_LIMIT]:
            joined = "+".join(k.value.rsplit(":", 1)[-1] for k in fu.kernel_ids)
            deep_items.append(
                OptimizationTrackItem(
                    track="deep_fusion_track",
                    target=joined,
                    basis="replayed_fusion",
                    headroom_us=fu.delta_ms * _NS_PER_US_SCALE,
                    detail=f"replayed {fu.difficulty} fusion (delta=-{fu.delta_ms:.4f}ms, db={fu.proof.double_buffered})",
                )
            )
    for op in op_physics:
        if len(deep_items) >= TRACK_TARGET_LIMIT:
            break
        heavy_write = op.hbm_write_share >= HEAVY_WRITE_SHARE_THRESHOLD or (
            bool(op.critical_pipes_us) and op.critical_pipes_us[0][0] == "hbm_write"
        )
        if op.diagnosis == "near_floor" and heavy_write:
            write_us = op.critical_pipes_us[0][1] if op.critical_pipes_us and op.critical_pipes_us[0][0] == "hbm_write" else op.gap_us
            deep_items.append(
                OptimizationTrackItem(
                    track="deep_fusion_track",
                    target=f"{op.family}({op.symbol})+consumer",
                    basis="heavy_write_op",
                    headroom_us=write_us,
                    detail=(
                        f"standalone near_floor (mbu={op.mbu * _PERCENT_MULTIPLIER:.1f}%) with heavy hbm_write; "
                        "fuse consumer to eliminate GM write-back"
                    ),
                )
            )
    for fb in fusion_boundaries:
        if len(deep_items) >= TRACK_TARGET_LIMIT:
            break
        if not fb.double_buffer_tile_fits:
            continue
        deep_items.append(
            OptimizationTrackItem(
                track="deep_fusion_track",
                target=f"{fb.producer_family}->{fb.consumer_family}",
                basis="gm_boundary",
                headroom_us=fb.est_gm_floor_us,
                detail=(
                    f"x{fb.edge_count} edges, gm_floor={fb.est_gm_floor_us / _NS_PER_US_SCALE:.3f}ms "
                    f"({fb.gm_floor_share_pct:.2f}% step), route={fb.handoff_route}, db_fits=True"
                ),
            )
        )
    return DualTrackRecommendations(fast_track=tuple(fast_items), deep_fusion_track=tuple(deep_items))


def build_observed_op_deltas(
    op_physics: Sequence[OpPhysicsSummary],
    observed_entries: Sequence[KernelTraceEntry],
) -> tuple[ObservedOpFloorDelta, ...]:
    """Match observed device trace kernels against modeled operator hardware floors."""
    if not op_physics or not observed_entries:
        return ()
    by_exact: dict[str, OpPhysicsSummary] = {}
    by_norm: dict[str, OpPhysicsSummary] = {}
    by_family: dict[str, OpPhysicsSummary] = {}
    for item in op_physics:
        sym_low = item.symbol.strip().lower()
        if sym_low and sym_low not in by_exact:
            by_exact[sym_low] = item
        norm = _normalize_op_token(item.symbol)
        if norm and norm not in by_norm:
            by_norm[norm] = item
        fam_low = item.family.strip().lower()
        if fam_low and fam_low not in by_family:
            by_family[fam_low] = item

    obs_by_symbol: dict[str, list[int]] = defaultdict(list)
    for entry in observed_entries:
        if entry.duration_ns is not None and entry.duration_ns > 0:
            obs_by_symbol[entry.symbol.strip()].append(entry.duration_ns)

    deltas: list[ObservedOpFloorDelta] = []
    for obs_sym, durations_ns in obs_by_symbol.items():
        low = obs_sym.lower()
        norm = _normalize_op_token(obs_sym)
        if low in by_exact:
            matched = by_exact[low]
        elif norm in by_norm:
            matched = by_norm[norm]
        else:
            candidate = next((
                item for key, item in by_norm.items() if norm and (key in norm or norm in key)
            ), None)
            if candidate is not None:
                matched = candidate
            elif norm in by_family:
                matched = by_family[norm]
            else:
                continue
        obs_calls = len(durations_ns)
        obs_total_us = sum(durations_ns) / _NS_PER_US_SCALE
        floor_per_call_us = (matched.l_star_us / matched.calls) if matched.calls > 0 else 0.0
        floor_scaled_us = floor_per_call_us * obs_calls
        ratio = (obs_total_us / floor_scaled_us) if floor_scaled_us > 0.0 else 0.0
        if matched.dominant_bound in _OVERHEAD_BOUND_TYPES or floor_scaled_us <= 0.0:
            diag: OpPhysicsDiagnosis = "overhead_bound"
        elif ratio <= NEAR_FLOOR_RATIO_CEILING:
            diag = "near_floor"
        else:
            diag = "underutilized_pipe"
        deltas.append(
            ObservedOpFloorDelta(
                symbol=obs_sym,
                family=matched.family,
                obs_calls=obs_calls,
                obs_total_us=obs_total_us,
                sim_total_us=matched.duration_us,
                floor_scaled_us=floor_scaled_us,
                obs_vs_floor_ratio=ratio,
                bound_type=matched.dominant_bound,
                diagnosis=diag,
                action_hint=_ACTION_HINT_BY_DIAGNOSIS[diag],
            )
        )
    return tuple(sorted(deltas, key=_observed_delta_sort_key))


def build_step_physics_profile(
    plan: PhysicalKernelPlan | None,
    receipt: EvaluatedOriginReceipt | None,
    *,
    logical_graph: LogicalModelGraph | None = None,
    include_opportunities: bool = False,
    max_opportunity_trials: int = DEFAULT_OPPORTUNITY_TRIALS,
    observed_entries: Sequence[KernelTraceEntry] = (),
    jobs: int | str | None = None,
    recorded: Slot[ModelingExecution] = EMPTY_SLOT,
) -> StepPhysicsProfile | None:
    """Build per-op MFU/MBU/pipes, GM fusion boundaries, and optional modeling opportunities."""
    if receipt is None:
        return None
    execution: ModelingExecution | None = None
    modeling_report: ModelingReport | None = None
    if include_opportunities and plan is not None:
        if recorded.present and recorded.value.trace.origin_receipt_sha256 != receipt.receipt_sha256:
            raise ModelingError("modeling_recorded_origin_mismatch")
        execution, modeling_report = _model_step(
            plan, receipt.scope, recorded,
            logical_graph=logical_graph,
            include_opportunities=True,
            max_trials=max_opportunity_trials,
            jobs=jobs,
        )
    op_physics = build_op_physics_summaries(receipt, execution=execution)
    fusion_boundaries = build_fusion_boundaries(plan, receipt) if plan is not None else ()
    observed_deltas = build_observed_op_deltas(op_physics, observed_entries) if observed_entries else ()
    tracks = build_dual_track_recommendations(op_physics, fusion_boundaries, modeling_report)
    return StepPhysicsProfile(
        op_physics=op_physics,
        fusion_boundaries=fusion_boundaries,
        modeling_report=modeling_report,
        observed_op_deltas=observed_deltas,
        optimization_tracks=tracks,
    )


def classify_op_region(op: PhysicalKernelOp) -> str:
    """Map one physical kernel op to a high-level semantic optimization region."""
    if op.family in _REGION_FAMILIES:
        return _REGION_FAMILIES[op.family]
    op_id = op.occurrence_key[-1].lower()
    if any(tok in op_id for tok in ("qkv", "o_proj", "attn", "rope", "kv_cache", "mla")):
        return "attention"
    if any(tok in op_id for tok in ("gate_up", "down", "mlp", "ffn", "swiglu")):
        return "ffn"
    if any(tok in op_id for tok in ("moe", "expert", "router", "dispatch", "combine")):
        return "moe"
    if any(tok in op_id for tok in ("allreduce", "allgather", "alltoall", "reducescatter", "pp")):
        return "comm"
    if any(tok in op_id for tok in ("embed", "lm_head", "final_norm")):
        return "embedding_lm_head"
    return op.family


def match_scope_occurrences(
    plan: PhysicalKernelPlan,
    target_scope: Sequence[str],
) -> tuple[OccurrenceKey, ...]:
    """Resolve intervention ``target_scope`` tokens to matching physical ``OccurrenceKey``s."""
    tokens = tuple(tok.strip().lower() for tok in target_scope if tok.strip())
    if not tokens:
        return ()
    matched: list[OccurrenceKey] = []
    seen: set[OccurrenceKey] = set()
    for _, rank_ops in plan.kernels_by_rank:
        for op in rank_ops:
            occ = op.occurrence_key
            if occ in seen:
                continue
            op_id_low = occ[-1].lower()
            fam_low = op.family.lower()
            region_low = classify_op_region(op).lower()
            sym_low = (op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id).lower()
            src_lows = tuple(src.lower() for src in op.source_logical_ids)
            if any(
                tok in op_id_low
                or tok in (fam_low, region_low)
                or tok in sym_low
                or any(tok in src for src in src_lows)
                for tok in tokens
            ):
                seen.add(occ)
                matched.append(occ)
    return tuple(matched)


def screen_scope_bounds(
    execution: ModelingExecution,
    plan: PhysicalKernelPlan,
    *,
    arm_id: str,
    target_scope: Sequence[str],
    target_ns: int,
) -> tuple[int | None, str, int | None, str, tuple[OccurrenceKey, ...]]:
    """Screen a localized scope via ``modeling.decision.screen_regions`` (0% false pruning)."""
    matched = match_scope_occurrences(plan, target_scope)
    if not matched or target_ns <= 0:
        return None, "", None, "", matched
    known = {leaf.program.occurrence_key for leaf in execution.trace.leaves}
    known_matched = tuple(occ for occ in matched if occ in known)
    if not known_matched:
        return None, "", None, "", matched
    decisions = screen_regions(
        execution,
        (DecisionCandidate(arm_id, known_matched),),
        target_ns=target_ns,
        baseline_plan=plan,
    )
    if not decisions:
        return None, "", None, "", matched
    dec = decisions[0]
    hard_ns = dec.hard_lower_ns.value if dec.hard_lower_ns.present and dec.hard_lower_ns.value > 0 else None
    cond_ns = (
        dec.fixed_environment_lower_ns.value
        if dec.fixed_environment_lower_ns.present and dec.fixed_environment_lower_ns.value > 0
        else None
    )
    hard_ref = f"decision.retained_bound:{arm_id}:{len(known_matched)}ops" if hard_ns is not None else ""
    cond_ref = (
        f"decision.fixed_environment_bound:{arm_id}:{len(known_matched)}ops"
        if cond_ns is not None
        else ""
    )
    return hard_ns, hard_ref, cond_ns, cond_ref, matched


def _model_step(
    plan: PhysicalKernelPlan, scope: ReceiptScope, recorded: Slot[ModelingExecution], *,
    logical_graph: LogicalModelGraph | None, include_opportunities: bool, max_trials: int, jobs: int | str | None,
) -> tuple[ModelingExecution, ModelingReport]:
    """Only decision consumers need the additional per-region screens."""
    if recorded.present:
        execution = recorded.value
        if execution.trace.physical_plan_sha256 != plan.physical_plan_sha256:
            raise ModelingError("modeling_recorded_plan_mismatch")
    else:
        _, execution = record_plan_execution(plan, scope)
    replay_slot: Slot[ModelingReplay] = EMPTY_SLOT
    if include_opportunities and logical_graph is not None and plan.execution_envelope.present:
        replay_slot = Slot.of(
            ModelingReplay(
                plan=plan,
                logical_graph=logical_graph,
                scope=scope,
                max_trials=max(1, max_trials),
                discover=True,
                jobs=jobs,
            )
        )
    report = build_modeling_report(execution, replay=replay_slot)
    return execution, report


def run_step_analysis(
    plan: PhysicalKernelPlan,
    *,
    scope: ReceiptScope = "model",
    target_reduction_pct: int | float = 10,
    logical_graph: LogicalModelGraph | None = None,
    include_opportunities: bool = False,
    max_trials: int = DEFAULT_OPPORTUNITY_TRIALS,
    jobs: int | str | None = None,
    recorded: Slot[ModelingExecution] = EMPTY_SLOT,
) -> StepDecisionAnalysis:
    """Compute the modeling report and region decision screens for one execution."""
    execution, report = _model_step(
        plan, scope, recorded, logical_graph=logical_graph, include_opportunities=include_opportunities,
        max_trials=max_trials, jobs=jobs,
    )
    span_ns = execution.trace.span_ns
    target_ns = max(1, round(span_ns * (100.0 - float(target_reduction_pct)) / 100.0))
    if target_ns >= span_ns and span_ns > 1:
        target_ns = span_ns - 1
    by_region: dict[str, list[OccurrenceKey]] = defaultdict(list)
    known = {leaf.program.occurrence_key for leaf in execution.trace.leaves}
    for _, rank_ops in plan.kernels_by_rank:
        for op in rank_ops:
            if op.occurrence_key in known:
                by_region[classify_op_region(op)].append(op.occurrence_key)
    candidates = tuple(
        DecisionCandidate(f"region:{name}", tuple(occs))
        for name, occs in sorted(by_region.items())
        if occs
    )
    region_decisions = (
        screen_regions(execution, candidates, target_ns=target_ns, baseline_plan=plan)
        if candidates and target_ns > 0
        else ()
    )
    return StepDecisionAnalysis(
        modeling_report=report,
        execution=execution,
        hard_lower_bound_ns=report.bounds.l_hw_global_ns,
        conditional_lower_bound_ns=report.bounds.l_arch_practical_ns,
        region_decisions=region_decisions,
    )
