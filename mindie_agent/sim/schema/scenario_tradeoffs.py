# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Co-design tradeoff, fusion bound, and comparison-stage L0 contracts.

[Role] Define immutable contracts for comparison stages, mega-fusion bounds,
  space-time tradeoffs, cross-hardware offloads, and co-design opportunities.
[Invariants] Strictly frozen dataclasses; zero inference-engine vendor imports.
[Timeouts & Locks] Pure in-memory validation; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot

from .common import ModelingError
from .json_wire import WireEncoder
from .operators import KERNEL_READINESS_VALUES, KernelReadiness
from .stack_contracts import REWRITE_TRACKS, RewriteTrack

DeploymentMode = Literal["colocated", "pd_disaggregated", "pd_prefill", "pd_decode"]
_DEPLOYMENT_MODE_LOOKUP: dict[str, DeploymentMode] = {
    "colocated": "colocated",
    "pd_disaggregated": "pd_disaggregated",
    "pd_prefill": "pd_prefill",
    "pd_decode": "pd_decode",
}
DEPLOYMENT_MODES = frozenset(_DEPLOYMENT_MODE_LOOKUP)
DEPLOYMENT_MODE_LIST_TEXT = "{colocated, pd_disaggregated, pd_prefill, pd_decode}"

DeploymentModeOrigin = Literal[
    "cli_flag", "api_argument", "launch_script", "comparison_branch", "serving_pool",
]
DEPLOYMENT_MODE_ORIGINS = frozenset({
    "cli_flag", "api_argument", "launch_script", "comparison_branch", "serving_pool",
})

VisionAccountingScope = Literal["text_backbone", "full_checkpoint"]
VISION_ACCOUNTING_SCOPES = frozenset({"text_backbone", "full_checkpoint"})

OptimizationMode = Literal["simulation", "modeling"]
OPTIMIZATION_MODES = frozenset({"simulation", "modeling"})

ExecutionStage = Literal["before", "config_only", "framework_rewrite", "after"]
EXECUTION_STAGES: tuple[ExecutionStage, ...] = (
    "before", "config_only", "framework_rewrite", "after",
)

StageOwner = Literal["baseline", "ops_config", "framework_python", "kernel_dev_tune"]
STAGE_OWNERS = frozenset({"baseline", "ops_config", "framework_python", "kernel_dev_tune"})

CoDesignKind = Literal[
    "mega_fusion", "space_time_tradeoff", "cross_hw_offload_multistream", "tiler_tune",
]
CO_DESIGN_KINDS = frozenset({
    "mega_fusion", "space_time_tradeoff", "cross_hw_offload_multistream", "tiler_tune",
})

SpaceTimeDirection = Literal["space_for_time", "time_for_space"]
SpaceTimeMechanism = Literal[
    "recover_ssm_snapshot_ring",
    "prepared_weight_materialization",
    "absorbed_kv_projection",
    "activation_recompute",
    "custom",
]
SPACE_TIME_MECHANISMS = frozenset({
    "recover_ssm_snapshot_ring",
    "prepared_weight_materialization",
    "absorbed_kv_projection",
    "activation_recompute",
    "custom",
})

OffloadSourceTier = Literal["host_ddr", "ssd", "remote_hbm", "local_hbm"]
OFFLOAD_SOURCE_TIERS = frozenset({"host_ddr", "ssd", "remote_hbm", "local_hbm"})

OffloadTransferEngine = Literal["h2d", "d2h", "sdma", "hccl", "aic_aiv_dual_stream"]
OFFLOAD_TRANSFER_ENGINES = frozenset({"h2d", "d2h", "sdma", "hccl", "aic_aiv_dual_stream"})

NONNEGATIVE = Slot.of(0)
POSITIVE = Slot.of(1)
FLOAT_TOL = 1e-9

def _req_str(value: JsonValue, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(code)
    return value.strip()


def _positive_float(value: float, code: str) -> float:
    if isinstance(value, bool):
        raise ModelingError(f"{code}:{value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelingError(f"{code}:{value!r}") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ModelingError(f"{code}:{value!r}")
    return num


def _finite_float(value: float, code: str, *, allow_negative: bool = False) -> float:
    if isinstance(value, bool):
        raise ModelingError(f"{code}:{value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelingError(f"{code}:{value!r}") from exc
    if not math.isfinite(num) or (not allow_negative and num < 0.0):
        raise ModelingError(f"{code}:{value!r}")
    return num


def _int_val(value: JsonValue, code: str, *, minimum: Slot[int] = EMPTY_SLOT) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"{code}:{value!r}")
    if minimum.present and value < minimum.value:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _validate_positive_slot(value: Slot[int], code: str) -> None:
    if value.present:
        _int_val(value.value, code, minimum=POSITIVE)


def validate_deployment_mode(mode: JsonValue) -> DeploymentMode:
    """Validate an explicit deployment mode; reject missing, ``auto``, or unknown values."""
    if not isinstance(mode, str) or not mode.strip():
        raise ModelingError(
            f"deployment_mode_required: explicit --deployment-mode must be one of "
            f"{DEPLOYMENT_MODE_LIST_TEXT}; required inputs: "
            "colocated (single pool with --ttft-ms + --tpot-ms), "
            "pd_disaggregated (disjoint P/D pools or split budget + transfer with --ttft-ms + --tpot-ms), "
            "pd_prefill (P pool with --ttft-ms; no decode TPOT/ITL), "
            "pd_decode (D pool with --tpot-ms + ReadyStateAssumption; TTFT=None)"
        )
    normalized = _DEPLOYMENT_MODE_LOOKUP.get(mode.strip().lower())
    if normalized is None:
        raise ModelingError(
            f"deployment_mode_invalid:{mode!r}: silent guessing/auto mode is forbidden; "
            f"specify explicit --deployment-mode in {DEPLOYMENT_MODE_LIST_TEXT}"
        )
    return normalized



@dataclass(frozen=True, slots=True)
class _ComparisonStageSpecFields:
    stage: ExecutionStage
    owner: StageOwner
    allowed_readiness: frozenset[KernelReadiness]
    allowed_rewrite_tracks: tuple[RewriteTrack, ...]
    description: str = ""


@dataclass(frozen=True, slots=True, init=False)
class ComparisonStageSpec(_ComparisonStageSpecFields):
    """One causal stage in the 4-stage / 3-owner Engine waterfall."""

    def __init__(
        self,
        stage: ExecutionStage,
        owner: StageOwner,
        allowed_readiness: frozenset[KernelReadiness],
        allowed_rewrite_tracks: tuple[RewriteTrack, ...],
        description: str = '',
    ) -> None:
        if stage not in EXECUTION_STAGES:
            raise ModelingError(f"comparison_stage_invalid:{stage!r}")
        if owner not in STAGE_OWNERS:
            raise ModelingError(f"comparison_stage_owner_invalid:{owner!r}")
        readiness = frozenset(allowed_readiness)
        if not readiness or any(item not in KERNEL_READINESS_VALUES for item in readiness):
            raise ModelingError(f"comparison_stage_readiness_invalid:{sorted(readiness)!r}")
        tracks = tuple(allowed_rewrite_tracks)
        if any(item not in REWRITE_TRACKS for item in tracks):
            raise ModelingError(f"comparison_stage_tracks_invalid:{tracks!r}")
        allowed_readiness = readiness
        allowed_rewrite_tracks = tracks
        _ComparisonStageSpecFields.__init__(
            self,
            stage=stage,
            owner=owner,
            allowed_readiness=allowed_readiness,
            allowed_rewrite_tracks=allowed_rewrite_tracks,
            description=description,
        )


def canonical_comparison_stages(
    optimization_mode: OptimizationMode,
    *,
    include_proposed_pr: bool = False,
) -> tuple[ComparisonStageSpec, ...]:
    """Return the canonical Engine comparison chain for ``simulation`` or ``modeling``."""
    if optimization_mode not in OPTIMIZATION_MODES:
        raise ModelingError(f"optimization_mode_invalid:{optimization_mode!r}")
    shipping_set: frozenset[KernelReadiness] = (
        frozenset({"shipping", "proposed_pr"}) if include_proposed_pr else frozenset({"shipping"})
    )
    before = ComparisonStageSpec(
        stage="before",
        owner="baseline",
        allowed_readiness=frozenset({"shipping"}),
        allowed_rewrite_tracks=(),
        description="Base shipping graph before config, framework, or kernel changes",
    )
    config_only = ComparisonStageSpec(
        stage="config_only",
        owner="ops_config",
        allowed_readiness=shipping_set,
        allowed_rewrite_tracks=("config",),
        description="Graph_cfg (Graph_C): parallelism, batching, and wired stack flags",
    )
    if optimization_mode == "simulation":
        after_sim = ComparisonStageSpec(
            stage="after",
            owner="ops_config",
            allowed_readiness=shipping_set,
            allowed_rewrite_tracks=("config",),
            description="Simulation After: shipping/proposed_pr only, zero synthesized kernels",
        )
        return (before, config_only, after_sim)
    framework_rewrite = ComparisonStageSpec(
        stage="framework_rewrite",
        owner="framework_python",
        allowed_readiness=shipping_set,
        allowed_rewrite_tracks=("config", "framework"),
        description="Graph_fwk: framework GraphIR/stream transforms over shipping kernels",
    )
    after_mod = ComparisonStageSpec(
        stage="after",
        owner="kernel_dev_tune",
        allowed_readiness=frozenset({
            "shipping", "proposed_pr", "synthesized_target", "tiler_extension",
        }),
        allowed_rewrite_tracks=("config", "framework", "kernel_new", "kernel_tune"),
        description="Graph_After: Pillars A+B+C lowered to executable KernelProgram + OwnerScheduleSpec",
    )
    return (before, config_only, framework_rewrite, after_mod)


@dataclass(frozen=True, slots=True)
class _MegaFusionBoundFields:
    region_op_ids: tuple[str, ...]
    exposed_before_ms: float
    boundary_lower_bound_ms: float
    tiled_engine_ms: float
    gain_ceiling_ms: float
    gain_expected_ms: float
    eliminated_gm_bytes: int
    ub_live_bytes: int
    ub_capacity_bytes: int
    requires_unabsorbed_split_cost_check: bool = True
    tilelang_simt_gain_ms: Slot[float] = EMPTY_SLOT
    tilelang_simd_or_ascendc_gain_ms: Slot[float] = EMPTY_SLOT
    ub_wall_warning: Slot[str] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class MegaFusionBound(_MegaFusionBoundFields):
    """Physical boundary lower bound vs tiled Engine expectation for a mega-fusion region."""

    def __init__(
        self,
        region_op_ids: tuple[str, ...],
        exposed_before_ms: float,
        boundary_lower_bound_ms: float,
        tiled_engine_ms: float,
        gain_ceiling_ms: float,
        gain_expected_ms: float,
        eliminated_gm_bytes: int,
        ub_live_bytes: int,
        ub_capacity_bytes: int,
        requires_unabsorbed_split_cost_check: bool = True,
        tilelang_simt_gain_ms: Slot[float] = EMPTY_SLOT,
        tilelang_simd_or_ascendc_gain_ms: Slot[float] = EMPTY_SLOT,
        ub_wall_warning: Slot[str] = EMPTY_SLOT,
    ) -> None:
        ops = tuple(_req_str(op, "mega_fusion_op_id_invalid") for op in region_op_ids)
        if not ops:
            raise ModelingError("mega_fusion_region_ops_required")
        before = _finite_float(exposed_before_ms, "mega_fusion_before_invalid")
        l_star = _finite_float(boundary_lower_bound_ms, "mega_fusion_lstar_invalid")
        tiled = _finite_float(tiled_engine_ms, "mega_fusion_tiled_invalid")
        ceil_gain = _finite_float(gain_ceiling_ms, "mega_fusion_gain_ceiling_invalid", allow_negative=True)
        exp_gain = _finite_float(gain_expected_ms, "mega_fusion_gain_expected_invalid", allow_negative=True)
        if tiled + FLOAT_TOL < l_star:
            raise ModelingError(
                f"mega_fusion_primal_below_boundary_bound:tiled={tiled}<l_star={l_star}"
            )
        if exp_gain > ceil_gain + FLOAT_TOL:
            raise ModelingError(
                f"mega_fusion_expected_exceeds_ceiling:expected={exp_gain}>ceiling={ceil_gain}"
            )
        if abs((before - l_star) - ceil_gain) > FLOAT_TOL:
            raise ModelingError("mega_fusion_gain_ceiling_inconsistent")
        if abs((before - tiled) - exp_gain) > FLOAT_TOL:
            raise ModelingError("mega_fusion_gain_expected_inconsistent")
        elim = _int_val(eliminated_gm_bytes, "mega_fusion_eliminated_gm_invalid", minimum=NONNEGATIVE)
        ub_live = _int_val(ub_live_bytes, "mega_fusion_ub_live_invalid", minimum=NONNEGATIVE)
        ub_cap = _int_val(ub_capacity_bytes, "mega_fusion_ub_cap_invalid", minimum=NONNEGATIVE)
        if ub_cap > 0 and ub_live > ub_cap:
            raise ModelingError(f"mega_fusion_ub_overflow:ub_live={ub_live}>ub_cap={ub_cap}")
        simt_gain = (
            Slot.of(_finite_float(tilelang_simt_gain_ms.value, "mega_fusion_tilelang_simt_gain_invalid", allow_negative=True))
            if tilelang_simt_gain_ms.present else EMPTY_SLOT
        )
        simd_gain = (
            Slot.of(_finite_float(tilelang_simd_or_ascendc_gain_ms.value, "mega_fusion_tilelang_simd_gain_invalid", allow_negative=True))
            if tilelang_simd_or_ascendc_gain_ms.present else EMPTY_SLOT
        )
        if simt_gain.present and simt_gain.value > ceil_gain + FLOAT_TOL:
            raise ModelingError(
                f"mega_fusion_simt_gain_exceeds_ceiling:simt={simt_gain.value}>ceiling={ceil_gain}"
            )
        if simd_gain.present and simd_gain.value > ceil_gain + FLOAT_TOL:
            raise ModelingError(
                f"mega_fusion_simd_gain_exceeds_ceiling:simd={simd_gain.value}>ceiling={ceil_gain}"
            )
        if simt_gain.present and simd_gain.present and simt_gain.value > simd_gain.value + FLOAT_TOL:
            raise ModelingError(
                f"mega_fusion_simt_gain_exceeds_simd:simt={simt_gain.value}>simd={simd_gain.value}"
            )
        warning: Slot[str] = EMPTY_SLOT
        if ub_wall_warning.present:
            if not isinstance(ub_wall_warning.value, str) or not ub_wall_warning.value.strip():
                raise ModelingError("mega_fusion_ub_wall_warning_invalid")
            warning = Slot.of(ub_wall_warning.value.strip())
        region_op_ids = ops
        exposed_before_ms = before
        boundary_lower_bound_ms = l_star
        tiled_engine_ms = tiled
        gain_ceiling_ms = ceil_gain
        gain_expected_ms = exp_gain
        eliminated_gm_bytes = elim
        ub_live_bytes = ub_live
        ub_capacity_bytes = ub_cap
        tilelang_simt_gain_ms = simt_gain
        tilelang_simd_or_ascendc_gain_ms = simd_gain
        ub_wall_warning = warning
        _MegaFusionBoundFields.__init__(
            self,
            region_op_ids=region_op_ids,
            exposed_before_ms=exposed_before_ms,
            boundary_lower_bound_ms=boundary_lower_bound_ms,
            tiled_engine_ms=tiled_engine_ms,
            gain_ceiling_ms=gain_ceiling_ms,
            gain_expected_ms=gain_expected_ms,
            eliminated_gm_bytes=eliminated_gm_bytes,
            ub_live_bytes=ub_live_bytes,
            ub_capacity_bytes=ub_capacity_bytes,
            requires_unabsorbed_split_cost_check=requires_unabsorbed_split_cost_check,
            tilelang_simt_gain_ms=tilelang_simt_gain_ms,
            tilelang_simd_or_ascendc_gain_ms=tilelang_simd_or_ascendc_gain_ms,
            ub_wall_warning=ub_wall_warning,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "region_op_ids": encode(self.region_op_ids),
            "exposed_before_ms": encode(self.exposed_before_ms),
            "boundary_lower_bound_ms": encode(self.boundary_lower_bound_ms),
            "tiled_engine_ms": encode(self.tiled_engine_ms),
            "gain_ceiling_ms": encode(self.gain_ceiling_ms),
            "gain_expected_ms": encode(self.gain_expected_ms),
            "eliminated_gm_bytes": encode(self.eliminated_gm_bytes),
            "ub_live_bytes": encode(self.ub_live_bytes),
            "ub_capacity_bytes": encode(self.ub_capacity_bytes),
            "requires_unabsorbed_split_cost_check": encode(self.requires_unabsorbed_split_cost_check),
            "tilelang_simt_gain_ms": encode(self.tilelang_simt_gain_ms),
            "tilelang_simd_or_ascendc_gain_ms": encode(self.tilelang_simd_or_ascendc_gain_ms),
            "ub_wall_warning": encode(self.ub_wall_warning),
        }


@dataclass(frozen=True, slots=True)
class _SpaceTimeTradeoffSpecFields:
    direction: SpaceTimeDirection
    mechanism: SpaceTimeMechanism
    delta_hbm_bytes: int
    free_hbm_headroom_bytes: int
    delta_step_ms: float
    delta_concurrency_per_dp: int
    delta_tps_per_die: float
    feasible_under_hbm_and_sla: bool


@dataclass(frozen=True, slots=True, init=False)
class SpaceTimeTradeoffSpec(_SpaceTimeTradeoffSpecFields):
    """Explicit HBM-vs-compute co-design trade-off (space-for-time or time-for-space)."""

    def __init__(
        self,
        direction: SpaceTimeDirection,
        mechanism: SpaceTimeMechanism,
        delta_hbm_bytes: int,
        free_hbm_headroom_bytes: int,
        delta_step_ms: float,
        delta_concurrency_per_dp: int,
        delta_tps_per_die: float,
        feasible_under_hbm_and_sla: bool,
    ) -> None:
        if direction not in {"space_for_time", "time_for_space"}:
            raise ModelingError(f"space_time_direction_invalid:{direction!r}")
        if mechanism not in SPACE_TIME_MECHANISMS:
            raise ModelingError(f"space_time_mechanism_invalid:{mechanism!r}")
        delta_hbm = _int_val(delta_hbm_bytes, "space_time_delta_hbm_invalid")
        headroom = _int_val(free_hbm_headroom_bytes, "space_time_headroom_invalid")
        if direction == "space_for_time" and delta_hbm < 0:
            raise ModelingError("space_time_space_for_time_requires_nonneg_delta_hbm")
        if direction == "time_for_space" and delta_hbm > 0:
            raise ModelingError("space_time_time_for_space_requires_nonpos_delta_hbm")
        if not isinstance(feasible_under_hbm_and_sla, bool):
            raise ModelingError("space_time_feasible_flag_invalid")
        if feasible_under_hbm_and_sla and delta_hbm > headroom:
            raise ModelingError(
                f"space_time_hbm_exceeds_headroom:delta={delta_hbm}>headroom={headroom}"
            )
        delta_hbm_bytes = delta_hbm
        free_hbm_headroom_bytes = headroom
        delta_step_ms = _finite_float(delta_step_ms, "space_time_step_ms_invalid", allow_negative=True)
        delta_concurrency_per_dp = _int_val(delta_concurrency_per_dp, "space_time_concurrency_invalid")
        delta_tps_per_die = _finite_float(delta_tps_per_die, "space_time_tps_invalid", allow_negative=True)
        _SpaceTimeTradeoffSpecFields.__init__(
            self,
            direction=direction,
            mechanism=mechanism,
            delta_hbm_bytes=delta_hbm_bytes,
            free_hbm_headroom_bytes=free_hbm_headroom_bytes,
            delta_step_ms=delta_step_ms,
            delta_concurrency_per_dp=delta_concurrency_per_dp,
            delta_tps_per_die=delta_tps_per_die,
            feasible_under_hbm_and_sla=feasible_under_hbm_and_sla,
        )


@dataclass(frozen=True, slots=True)
class _CrossHwOffloadSpecFields:
    target_component: str
    source_tier: OffloadSourceTier
    transfer_engine: OffloadTransferEngine
    compute_hide_window_ms: float
    transfer_ms: float
    net_exposed_ms: float
    freed_hbm_bytes: int
    delta_concurrency_per_dp: int
    delta_tps_per_die: float


@dataclass(frozen=True, slots=True, init=False)
class CrossHwOffloadSpec(_CrossHwOffloadSpecFields):
    """Cross-tier offload / multistream hide-window contract."""

    def __init__(
        self,
        target_component: str,
        source_tier: OffloadSourceTier,
        transfer_engine: OffloadTransferEngine,
        compute_hide_window_ms: float,
        transfer_ms: float,
        net_exposed_ms: float,
        freed_hbm_bytes: int,
        delta_concurrency_per_dp: int,
        delta_tps_per_die: float,
    ) -> None:
        target_component = _req_str(target_component, "cross_hw_component_required")
        if source_tier not in OFFLOAD_SOURCE_TIERS:
            raise ModelingError(f"cross_hw_source_tier_invalid:{source_tier!r}")
        if transfer_engine not in OFFLOAD_TRANSFER_ENGINES:
            raise ModelingError(f"cross_hw_transfer_engine_invalid:{transfer_engine!r}")
        hide_ms = _finite_float(compute_hide_window_ms, "cross_hw_hide_window_invalid")
        xfer_ms = _finite_float(transfer_ms, "cross_hw_transfer_ms_invalid")
        exposed_ms = _finite_float(net_exposed_ms, "cross_hw_net_exposed_invalid")
        expected = max(0.0, xfer_ms - hide_ms)
        if abs(exposed_ms - expected) > FLOAT_TOL:
            raise ModelingError(
                f"cross_hw_net_exposed_inconsistent:got={exposed_ms}:expected={expected}"
            )
        compute_hide_window_ms = hide_ms
        transfer_ms = xfer_ms
        net_exposed_ms = exposed_ms
        freed_hbm_bytes = _int_val(freed_hbm_bytes, "cross_hw_freed_hbm_invalid", minimum=NONNEGATIVE)
        delta_concurrency_per_dp = _int_val(delta_concurrency_per_dp, "cross_hw_concurrency_invalid")
        delta_tps_per_die = _finite_float(delta_tps_per_die, "cross_hw_tps_invalid", allow_negative=True)
        _CrossHwOffloadSpecFields.__init__(
            self,
            target_component=target_component,
            source_tier=source_tier,
            transfer_engine=transfer_engine,
            compute_hide_window_ms=compute_hide_window_ms,
            transfer_ms=transfer_ms,
            net_exposed_ms=net_exposed_ms,
            freed_hbm_bytes=freed_hbm_bytes,
            delta_concurrency_per_dp=delta_concurrency_per_dp,
            delta_tps_per_die=delta_tps_per_die,
        )


@dataclass(frozen=True, slots=True)
class _CoDesignOpportunityFields:
    opportunity_id: str
    kind: CoDesignKind
    track: RewriteTrack
    readiness: KernelReadiness
    title: str
    evidence_refs: tuple[str, ...] = ()
    mega_fusion: Slot[MegaFusionBound] = EMPTY_SLOT
    space_time: Slot[SpaceTimeTradeoffSpec] = EMPTY_SLOT
    cross_hw: Slot[CrossHwOffloadSpec] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class CoDesignOpportunity(_CoDesignOpportunityFields):
    """Typed co-design opportunity record shared across ComparisonPlan, Sheet 4, and agent_brief."""

    def __init__(
        self,
        opportunity_id: str,
        kind: CoDesignKind,
        track: RewriteTrack,
        readiness: KernelReadiness,
        title: str,
        evidence_refs: tuple[str, ...] = (),
        mega_fusion: Slot[MegaFusionBound] = EMPTY_SLOT,
        space_time: Slot[SpaceTimeTradeoffSpec] = EMPTY_SLOT,
        cross_hw: Slot[CrossHwOffloadSpec] = EMPTY_SLOT,
    ) -> None:
        opportunity_id = _req_str(opportunity_id, "codesign_opportunity_id_required")
        title = _req_str(title, "codesign_title_required")
        if kind not in CO_DESIGN_KINDS:
            raise ModelingError(f"codesign_kind_invalid:{kind!r}")
        if track not in REWRITE_TRACKS:
            raise ModelingError(f"codesign_track_invalid:{track!r}")
        if readiness not in KERNEL_READINESS_VALUES:
            raise ModelingError(f"codesign_readiness_invalid:{readiness!r}")
        evidence_refs = tuple(str(r) for r in evidence_refs)
        _CoDesignOpportunityFields.__init__(
            self,
            opportunity_id=opportunity_id,
            kind=kind,
            track=track,
            readiness=readiness,
            title=title,
            evidence_refs=evidence_refs,
            mega_fusion=mega_fusion,
            space_time=space_time,
            cross_hw=cross_hw,
        )
        self._validate_payload()

    def _validate_payload(self) -> None:
        if self.kind == "mega_fusion":
            if (not self.mega_fusion.present or not isinstance(self.mega_fusion.value, MegaFusionBound)) or self.space_time.present or self.cross_hw.present:
                raise ModelingError("codesign_mega_fusion_payload_mismatch")
        elif self.kind == "space_time_tradeoff":
            if (not self.space_time.present or not isinstance(self.space_time.value, SpaceTimeTradeoffSpec)) or self.mega_fusion.present or self.cross_hw.present:
                raise ModelingError("codesign_space_time_payload_mismatch")
        elif self.kind == "cross_hw_offload_multistream":
            if (not self.cross_hw.present or not isinstance(self.cross_hw.value, CrossHwOffloadSpec)) or self.mega_fusion.present or self.space_time.present:
                raise ModelingError("codesign_cross_hw_payload_mismatch")
        elif self.kind == "tiler_tune":
            if self.space_time.present or self.cross_hw.present:
                raise ModelingError("codesign_tiler_tune_payload_mismatch")
            if self.mega_fusion.present and (not self.mega_fusion.present or not isinstance(self.mega_fusion.value, MegaFusionBound)):
                raise ModelingError("codesign_tiler_tune_bound_invalid")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "opportunity_id": encode(self.opportunity_id),
            "kind": encode(self.kind),
            "track": encode(self.track),
            "readiness": encode(self.readiness),
            "title": encode(self.title),
            "evidence_refs": encode(self.evidence_refs),
            "mega_fusion": encode(self.mega_fusion),
            "space_time": encode(self.space_time),
            "cross_hw": encode(self.cross_hw),
        }


req_str = _req_str
positive_float = _positive_float
finite_float = _finite_float
int_val = _int_val
validate_positive_slot = _validate_positive_slot
