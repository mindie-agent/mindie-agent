# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable scenario, deployment-mode, SLA, stage, and co-design contracts.

[Role] Define the single-spine L0 scenario boundary: explicit ``DeploymentMode``
  (zero silent ``auto`` guessing), ``OptimizationMode`` (``simulation`` vs
  ``modeling``), 4-stage / 3-owner ``ExecutionStage`` causal chain,
  ``SLAContract``, ``ConcurrencyLimits``, ``ReadyStateAssumption``, ``PoolSpec``,
  ``DeploymentOutcome``, ``ScenarioContract``, ``CoDesignOpportunity``
  (``MegaFusionBound``, ``SpaceTimeTradeoffSpec``, ``CrossHwOffloadSpec``),
  ``validate_scenario_contract``, and domain-aware
  ``resolve_default_stack_for_domain``.
[Invariants] Zero inference-engine vendor names or imports reside in this
  module. Missing or ambiguous deployment modes raise crisp ``ModelingError``
  listing ``{colocated, pd_disaggregated, pd_prefill, pd_decode}``. Nullable
  ``ttft_ms`` / ``tpot_ms`` are never silently coerced to numeric defaults.
  ``pd_decode`` requires an explicit ``ReadyStateAssumption`` and forbids
  prompt-arrival TTFT; ``pd_prefill`` forbids decode TPOT/ITL. ``simulation``
  mode forbids ``synthesized_target`` / ``tiler_extension`` rewrites.
[Timeouts & Locks] Pure in-memory validation and hashing; no I/O or locks.
[Side-Effect Policy] Strictly frozen dataclasses; zero input mutation.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.origin_receipt import MemoryCapacityReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Metric, Slot
from mindie_agent.sim.schema.json_wire import WireEncoder, encode_json, literal_names, project_json

from .checkpoint import CheckpointQuantMap
from .common import ModelingError
from .hardware import Hardware
from .model import LayerPlan, ModelSpec, SloSpec, WorkloadSpec
from .operators import KERNEL_READINESS_VALUES, KernelReadiness
from .parallel import ParallelSpec, local_kv_heads, local_query_heads
from .stack import (
    REWRITE_TRACKS,
    STACK_TRACKS,
    WORK_UNIT_KINDS,
    WORKLOAD_DOMAINS,
    PdKvTransferSpec,
    ResolvedStackOptions,
    RewriteTrack,
    RuntimeQuantPlan,
    StackCapabilitySpec,
    StackLoweringPlan,
    StackTrack,
    WorkloadDomain,
    WorkUnitKind,
)
from .workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE, SpeculativeWorkloadPolicy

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

OptimizationMode = Literal["simulation", "modeling"]
OPTIMIZATION_MODES = frozenset({"simulation", "modeling"})

ExecutionStage = Literal["before", "config_only", "framework_rewrite", "after"]
EXECUTION_STAGES: tuple[ExecutionStage, ...] = (
    "before", "config_only", "framework_rewrite", "after",
)

StageOwner = Literal["baseline", "ops_config", "framework_python", "kernel_dev_tune"]
STAGE_OWNERS = frozenset({"baseline", "ops_config", "framework_python", "kernel_dev_tune"})

OutcomeStatus = Literal["feasible", "infeasible", "unmodeled", "budget_incomplete"]
OUTCOME_STATUSES = frozenset({"feasible", "infeasible", "unmodeled", "budget_incomplete"})

ReadyStateSource = Literal["pre_populated_hbm", "pooled_dram_restore", "pooled_ssd_restore"]
READY_STATE_SOURCES = frozenset({
    "pre_populated_hbm", "pooled_dram_restore", "pooled_ssd_restore",
})

VisionAccountingScope = Literal["text_backbone", "full_checkpoint"]
VISION_ACCOUNTING_SCOPES = frozenset({"text_backbone", "full_checkpoint"})

PoolRole = Literal["colocated", "prefill", "decode"]
POOL_ROLES = frozenset({"colocated", "prefill", "decode"})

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

SIMULATION_ALLOWED_READINESS = frozenset({"shipping", "proposed_pr"})
DOMAIN_WORK_UNITS: dict[WorkloadDomain, frozenset[WorkUnitKind]] = {
    "llm": frozenset({"prefill_decode_step"}),
    "vlm": frozenset({"prefill_decode_step", "vision_encode"}),
    "diffusion": frozenset({"denoise_timestep", "vae_decode", "text_encode"}),
    "custom": frozenset({
        "prefill_decode_step",
        "denoise_timestep",
        "vae_decode",
        "text_encode",
        "vision_encode",
        "custom_step",
    }),
}
if TYPE_CHECKING:
    from .case import Case


NONNEGATIVE = Slot.of(0)
POSITIVE = Slot.of(1)
FLOAT_TOL = 1e-9
MIN_DISAGGREGATED_DEVICES = 2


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
class _PoolSpecFields:
    pool_id: str
    role: PoolRole
    num_devices: int
    device_ids: tuple[int, ...] = ()
    parallel: Slot[ParallelSpec] = EMPTY_SLOT
    speculative_k: int = 0
    instances: int = 1


@dataclass(frozen=True, slots=True, init=False)
class PoolSpec(_PoolSpecFields):
    """One physical device pool bound to a serving role."""

    def __init__(
        self,
        pool_id: str,
        role: PoolRole,
        num_devices: int,
        device_ids: tuple[int, ...] = (),
        parallel: Slot[ParallelSpec] = EMPTY_SLOT,
        speculative_k: int = 0,
        instances: int = 1,
    ) -> None:
        pool_id = _req_str(pool_id, "pool_id_required")
        if role not in POOL_ROLES:
            raise ModelingError(f"pool_role_invalid:{role!r}")
        num = _int_val(num_devices, "pool_num_devices_invalid", minimum=POSITIVE)
        num_devices = num
        ids = tuple(_int_val(d, "pool_device_id_invalid", minimum=NONNEGATIVE) for d in device_ids)
        if ids and len(set(ids)) != len(ids):
            raise ModelingError(f"pool_duplicate_device_ids:{pool_id}")
        if ids and len(ids) != num:
            raise ModelingError(
                f"pool_device_count_mismatch:{pool_id}:len={len(ids)}!=num_devices={num}"
            )
        device_ids = ids
        instances = _int_val(instances, "pool_instances_invalid", minimum=POSITIVE)
        if num % instances:
            raise ModelingError(f"pool_instances_do_not_divide_devices:{pool_id}")
        if parallel.present and not isinstance(parallel.value, ParallelSpec):
            raise ModelingError("pool_parallel_invalid")
        if parallel.present:
            world = parallel.value.world_size
            if world > num:
                raise ModelingError(f"pool_parallel_exceeds_devices:{world}>{num}")
            if ids and world != len(ids):
                raise ModelingError(f"pool_parallel_device_ids_mismatch:{world}!={len(ids)}")
        speculative_k = _int_val(speculative_k, "pool_spec_k_invalid", minimum=NONNEGATIVE)
        _PoolSpecFields.__init__(
            self,
            pool_id=pool_id,
            role=role,
            num_devices=num_devices,
            device_ids=device_ids,
            parallel=parallel,
            speculative_k=speculative_k,
            instances=instances,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "pool_id": encode(self.pool_id),
            "role": encode(self.role),
            "num_devices": encode(self.num_devices),
            "device_ids": encode(self.device_ids),
            "parallel": encode(self.parallel),
            "speculative_k": encode(self.speculative_k),
            "instances": encode(self.instances),
        }


@dataclass(frozen=True, slots=True)
class _ReadyStateAssumptionFields:
    source: ReadyStateSource
    context_tokens: int
    layout: str
    owner_ranges: tuple[tuple[int, int, int], ...] = ()
    capacity_bytes: int = 0
    cache_abi_digests: tuple[str, ...] = ()
    restore_transfer_spec: Slot[PdKvTransferSpec] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class ReadyStateAssumption(_ReadyStateAssumptionFields):
    """Explicit ready KV/state context, layout, ownership, and optional restore cost for pd_decode."""

    def __init__(
        self,
        source: ReadyStateSource,
        context_tokens: int,
        layout: str,
        owner_ranges: tuple[tuple[int, int, int], ...] = (),
        capacity_bytes: int = 0,
        cache_abi_digests: tuple[str, ...] = (),
        restore_transfer_spec: Slot[PdKvTransferSpec] = EMPTY_SLOT,
    ) -> None:
        if source not in READY_STATE_SOURCES:
            raise ModelingError(f"ready_state_source_invalid:{source!r}")
        context_tokens = _int_val(context_tokens, "ready_state_context_invalid", minimum=POSITIVE)
        layout = _req_str(layout, "ready_state_layout_required")
        capacity_bytes = _int_val(capacity_bytes, "ready_state_capacity_invalid", minimum=NONNEGATIVE)
        ranges: list[tuple[int, int, int]] = []
        for item in owner_ranges:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ModelingError("ready_state_owner_range_invalid")
            rank = _int_val(item[0], "ready_state_owner_rank_invalid", minimum=NONNEGATIVE)
            start = _int_val(item[1], "ready_state_owner_start_invalid", minimum=NONNEGATIVE)
            end = _int_val(item[2], "ready_state_owner_end_invalid", minimum=NONNEGATIVE)
            if end < start:
                raise ModelingError(f"ready_state_owner_range_order_invalid:{start}>{end}")
            ranges.append((rank, start, end))
        owner_ranges = tuple(ranges)
        cache_abi_digests = tuple(str(d) for d in cache_abi_digests)
        if source in {"pooled_dram_restore", "pooled_ssd_restore"} and not restore_transfer_spec.present:
            raise ModelingError(
                f"ready_state_pooled_restore_requires_transfer_spec:{source}"
            )
        _ReadyStateAssumptionFields.__init__(
            self,
            source=source,
            context_tokens=context_tokens,
            layout=layout,
            owner_ranges=owner_ranges,
            capacity_bytes=capacity_bytes,
            cache_abi_digests=cache_abi_digests,
            restore_transfer_spec=restore_transfer_spec,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "source": encode(self.source),
            "context_tokens": encode(self.context_tokens),
            "layout": encode(self.layout),
            "owner_ranges": encode(self.owner_ranges),
            "capacity_bytes": encode(self.capacity_bytes),
            "cache_abi_digests": encode(self.cache_abi_digests),
            "restore_transfer_spec": encode(self.restore_transfer_spec),
        }


@dataclass(frozen=True, slots=True)
class _SLAContractFields:
    ttft_ms: Slot[float] = EMPTY_SLOT
    tpot_ms: Slot[float] = EMPTY_SLOT
    itl_ms: Slot[float] = EMPTY_SLOT
    e2e_ms: Slot[float] = EMPTY_SLOT
    ttft_boundary: Literal[
        "arrival_to_first_token", "prefill_completion_only", "unavailable",
    ] = "arrival_to_first_token"
    tpot_boundary: Literal[
        "inter_token_decode", "ready_state_decode", "unavailable",
    ] = "inter_token_decode"


@dataclass(frozen=True, slots=True, init=False)
class SLAContract(_SLAContractFields):
    """SLA limits and explicit measurement boundaries."""

    def __init__(
        self,
        ttft_ms: Slot[float] = EMPTY_SLOT,
        tpot_ms: Slot[float] = EMPTY_SLOT,
        itl_ms: Slot[float] = EMPTY_SLOT,
        e2e_ms: Slot[float] = EMPTY_SLOT,
        ttft_boundary: Literal[
            "arrival_to_first_token", "prefill_completion_only", "unavailable",
        ] = "arrival_to_first_token",
        tpot_boundary: Literal[
            "inter_token_decode", "ready_state_decode", "unavailable",
        ] = "inter_token_decode",
    ) -> None:
        if ttft_ms.present:
            ttft_ms = Slot.of(_positive_float(ttft_ms.value, "sla_ttft_invalid"))
        if tpot_ms.present:
            tpot_ms = Slot.of(_positive_float(tpot_ms.value, "sla_tpot_invalid"))
        if itl_ms.present:
            itl_ms = Slot.of(_positive_float(itl_ms.value, "sla_itl_invalid"))
        if e2e_ms.present:
            e2e_ms = Slot.of(_positive_float(e2e_ms.value, "sla_e2e_invalid"))
        if ttft_boundary not in {"arrival_to_first_token", "prefill_completion_only", "unavailable"}:
            raise ModelingError(f"sla_ttft_boundary_invalid:{ttft_boundary!r}")
        if tpot_boundary not in {"inter_token_decode", "ready_state_decode", "unavailable"}:
            raise ModelingError(f"sla_tpot_boundary_invalid:{tpot_boundary!r}")
        if ttft_boundary == "unavailable" and ttft_ms.present:
            raise ModelingError("sla_ttft_limit_set_when_boundary_unavailable")
        if tpot_boundary == "unavailable" and (tpot_ms.present or itl_ms.present):
            raise ModelingError("sla_decode_limit_set_when_boundary_unavailable")
        _SLAContractFields.__init__(self, ttft_ms, tpot_ms, itl_ms, e2e_ms, ttft_boundary, tpot_boundary)

    def to_slo_spec(self) -> SloSpec:
        return SloSpec(
            ttft_ms=self.ttft_ms,
            tpot_ms=self.tpot_ms,
            itl_ms=self.itl_ms,
            e2e_ms=self.e2e_ms,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "ttft_ms": encode(self.ttft_ms),
            "tpot_ms": encode(self.tpot_ms),
            "itl_ms": encode(self.itl_ms),
            "e2e_ms": encode(self.e2e_ms),
            "ttft_boundary": encode(self.ttft_boundary),
            "tpot_boundary": encode(self.tpot_boundary),
        }


@dataclass(frozen=True, slots=True)
class ConcurrencyLimits:
    """Strictly separates runtime admission limit, workload demand, and solver search cap."""

    runtime_max_num_seqs: Slot[int] = EMPTY_SLOT
    runtime_max_num_seqs_origin: str = "unset"
    workload_requested_concurrency: Slot[int] = EMPTY_SLOT
    solver_search_cap: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _validate_positive_slot(self.runtime_max_num_seqs, "limits_runtime_max_seqs_invalid")
        _validate_positive_slot(self.workload_requested_concurrency, "limits_requested_concurrency_invalid")
        _validate_positive_slot(self.solver_search_cap, "limits_solver_cap_invalid")
        if not isinstance(self.runtime_max_num_seqs_origin, str) or not self.runtime_max_num_seqs_origin.strip():
            raise ModelingError("limits_origin_invalid")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "runtime_max_num_seqs": encode(self.runtime_max_num_seqs),
            "runtime_max_num_seqs_origin": encode(self.runtime_max_num_seqs_origin),
            "workload_requested_concurrency": encode(self.workload_requested_concurrency),
            "solver_search_cap": encode(self.solver_search_cap),
        }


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


@dataclass(frozen=True, slots=True)
class _ScenarioContractFields:
    deployment_mode: DeploymentMode
    deployment_mode_origin: DeploymentModeOrigin
    workload_domain: WorkloadDomain
    work_unit_kind: WorkUnitKind
    model: ModelSpec
    checkpoint: CheckpointQuantMap
    stack_id: str
    stack_track: StackTrack
    stack_options: ResolvedStackOptions
    quant_plan: RuntimeQuantPlan
    lowering_plan: StackLoweringPlan
    hardware: Hardware
    primitive_table_digest: str
    optimization_mode: OptimizationMode = "simulation"
    execution_stage: ExecutionStage = "before"
    sla: SLAContract = SLAContract()
    limits: ConcurrencyLimits = ConcurrencyLimits()
    workload: Slot[WorkloadSpec] = EMPTY_SLOT
    num_devices: Slot[int] = EMPTY_SLOT
    pools: tuple[PoolSpec, ...] = ()
    allow_solver_pd_split: bool = False
    ready_state: Slot[ReadyStateAssumption] = EMPTY_SLOT
    pd_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT
    pinned_parallel: tuple[tuple[str, int], ...] = ()
    vision_accounting: VisionAccountingScope = "text_backbone"
    provenance: tuple[tuple[str, str], ...] = ()
    speculative_policy: Slot[SpeculativeWorkloadPolicy] = EMPTY_SLOT
    parallel: Slot[ParallelSpec] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class ScenarioContract(_ScenarioContractFields):
    """Single immutable, validated scenario contract binding all inputs and plugin plans."""

    def __init__(
        self,
        deployment_mode: DeploymentMode,
        deployment_mode_origin: DeploymentModeOrigin,
        workload_domain: WorkloadDomain,
        work_unit_kind: WorkUnitKind,
        model: ModelSpec,
        checkpoint: CheckpointQuantMap,
        stack_id: str,
        stack_track: StackTrack,
        stack_options: ResolvedStackOptions,
        quant_plan: RuntimeQuantPlan,
        lowering_plan: StackLoweringPlan,
        hardware: Hardware,
        primitive_table_digest: str,
        optimization_mode: OptimizationMode = 'simulation',
        execution_stage: ExecutionStage = 'before',
        sla: SLAContract = SLAContract(),
        limits: ConcurrencyLimits = ConcurrencyLimits(),
        workload: Slot[WorkloadSpec] = EMPTY_SLOT,
        num_devices: Slot[int] = EMPTY_SLOT,
        pools: tuple[PoolSpec, ...] = (),
        allow_solver_pd_split: bool = False,
        ready_state: Slot[ReadyStateAssumption] = EMPTY_SLOT,
        pd_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT,
        pinned_parallel: tuple[tuple[str, int], ...] = (),
        vision_accounting: VisionAccountingScope = 'text_backbone',
        provenance: tuple[tuple[str, str], ...] = (),
        speculative_policy: Slot[SpeculativeWorkloadPolicy] = EMPTY_SLOT,
        parallel: Slot[ParallelSpec] = EMPTY_SLOT,
    ) -> None:
        mode = validate_deployment_mode(deployment_mode)
        deployment_mode = mode
        pools = tuple(pools)
        pinned_parallel = tuple((str(k), _int_val(v, "scenario_pinned_parallel_invalid", minimum=POSITIVE)) for k, v in pinned_parallel)
        provenance = tuple((str(k), str(v)) for k, v in provenance)
        _ScenarioContractFields.__init__(
            self,
            deployment_mode=deployment_mode,
            deployment_mode_origin=deployment_mode_origin,
            workload_domain=workload_domain,
            work_unit_kind=work_unit_kind,
            model=model,
            checkpoint=checkpoint,
            stack_id=stack_id,
            stack_track=stack_track,
            stack_options=stack_options,
            quant_plan=quant_plan,
            lowering_plan=lowering_plan,
            hardware=hardware,
            primitive_table_digest=primitive_table_digest,
            optimization_mode=optimization_mode,
            execution_stage=execution_stage,
            sla=sla,
            limits=limits,
            workload=workload,
            num_devices=num_devices,
            pools=pools,
            allow_solver_pd_split=allow_solver_pd_split,
            ready_state=ready_state,
            pd_transfer=pd_transfer,
            pinned_parallel=pinned_parallel,
            vision_accounting=vision_accounting,
            provenance=provenance,
            speculative_policy=speculative_policy,
            parallel=parallel,
        )
        validate_scenario_contract(self)

    def digest(self) -> str:
        """Identify the complete frozen contract, including placement and per-layer ABIs."""
        encoded = encode_json(project_json(self), ensure_ascii=True)
        return hashlib.sha256(encoded.encode()).hexdigest()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "deployment_mode": encode(self.deployment_mode),
            "deployment_mode_origin": encode(self.deployment_mode_origin),
            "workload_domain": encode(self.workload_domain),
            "work_unit_kind": encode(self.work_unit_kind),
            "model": encode(self.model),
            "checkpoint": encode(self.checkpoint),
            "stack_id": encode(self.stack_id),
            "stack_track": encode(self.stack_track),
            "stack_options": encode(self.stack_options),
            "quant_plan": encode(self.quant_plan),
            "lowering_plan": encode(self.lowering_plan),
            "hardware": encode(self.hardware),
            "primitive_table_digest": encode(self.primitive_table_digest),
            "optimization_mode": encode(self.optimization_mode),
            "execution_stage": encode(self.execution_stage),
            "sla": encode(self.sla),
            "limits": encode(self.limits),
            "workload": encode(self.workload),
            "num_devices": encode(self.num_devices),
            "pools": encode(self.pools),
            "allow_solver_pd_split": encode(self.allow_solver_pd_split),
            "ready_state": encode(self.ready_state),
            "pd_transfer": encode(self.pd_transfer),
            "pinned_parallel": encode(self.pinned_parallel),
            "vision_accounting": encode(self.vision_accounting),
            "provenance": encode(self.provenance),
            "speculative_policy": encode(self.speculative_policy),
            "parallel": encode(self.parallel),
        }



@dataclass(frozen=True, slots=True)
class _DeploymentOutcomeFields:
    status: OutcomeStatus
    deployment_mode: DeploymentMode
    actual_transfer_mode: str = "none"
    limiting_constraint: str = ""
    physical_b_vram_max: int = 0
    configured_max_num_seqs: int = 0
    feasible_b_per_dp: int = 0
    requested_concurrency: Slot[int] = EMPTY_SLOT
    verified_ttft_ms: Metric[float] = Metric.unobserved()
    verified_tpot_ms: Metric[float] = Metric.unobserved()
    ttft_availability: Literal["measured", "unconstrained", "unavailable"] = "measured"
    tpot_availability: Literal["measured", "unconstrained", "unavailable"] = "measured"
    winner_case: Slot[Case] = EMPTY_SLOT
    prefill_case: Slot[Case] = EMPTY_SLOT
    decode_case: Slot[Case] = EMPTY_SLOT
    capacity_receipt: Slot[MemoryCapacityReceipt] = EMPTY_SLOT
    search_coverage: tuple[tuple[str, int], ...] = ()


_UNOBSERVED_FLOAT: Metric[float] = Metric.unobserved()
_UNOBSERVED_INT: Metric[int] = Metric.unobserved()


@dataclass(frozen=True, slots=True, init=False)
class DeploymentOutcome(_DeploymentOutcomeFields):
    """Honest solver deployment outcome separating feasible winners from infeasible/incomplete runs."""

    def __init__(
        self,
        status: OutcomeStatus,
        deployment_mode: DeploymentMode,
        actual_transfer_mode: str = 'none',
        limiting_constraint: str = '',
        physical_b_vram_max: int = 0,
        configured_max_num_seqs: int = 0,
        feasible_b_per_dp: int = 0,
        requested_concurrency: Slot[int] = EMPTY_SLOT,
        verified_ttft_ms: Metric[float] = _UNOBSERVED_FLOAT,
        verified_tpot_ms: Metric[float] = _UNOBSERVED_FLOAT,
        ttft_availability: Literal['measured', 'unconstrained', 'unavailable'] = 'measured',
        tpot_availability: Literal['measured', 'unconstrained', 'unavailable'] = 'measured',
        winner_case: Slot[Case] = EMPTY_SLOT,
        prefill_case: Slot[Case] = EMPTY_SLOT,
        decode_case: Slot[Case] = EMPTY_SLOT,
        capacity_receipt: Slot[MemoryCapacityReceipt] = EMPTY_SLOT,
        search_coverage: tuple[tuple[str, int], ...] = (),
    ) -> None:
        if status not in OUTCOME_STATUSES:
            raise ModelingError(f"deployment_outcome_status_invalid:{status!r}")
        mode = validate_deployment_mode(deployment_mode)
        deployment_mode = mode
        if verified_ttft_ms.status == "present":
            verified_ttft_ms = Metric.present(_positive_float(verified_ttft_ms.value, "outcome_ttft_invalid"))
        if verified_tpot_ms.status == "present":
            verified_tpot_ms = Metric.present(_positive_float(verified_tpot_ms.value, "outcome_tpot_invalid"))
        physical_b_vram_max = _int_val(physical_b_vram_max, "outcome_b_vram_invalid", minimum=NONNEGATIVE)
        configured_max_num_seqs = _int_val(configured_max_num_seqs, "outcome_max_seqs_invalid", minimum=NONNEGATIVE)
        feasible_b_per_dp = _int_val(feasible_b_per_dp, "outcome_b_feasible_invalid", minimum=NONNEGATIVE)
        if status != "feasible" and winner_case.present:
            raise ModelingError(f"deployment_outcome_winner_forbidden_for_status:{status}")
        if status == "infeasible" and feasible_b_per_dp != 0:
            raise ModelingError(f"deployment_outcome_infeasible_must_have_zero_batch:{feasible_b_per_dp}")
        if mode == "pd_decode" and verified_ttft_ms.status == "present":
            raise ModelingError("deployment_outcome_pd_decode_ttft_must_be_none")
        if mode == "pd_prefill" and verified_tpot_ms.status == "present":
            raise ModelingError("deployment_outcome_pd_prefill_tpot_must_be_none")
        search_coverage = tuple((str(k), _int_val(v, "outcome_coverage_invalid", minimum=NONNEGATIVE)) for k, v in search_coverage)
        _DeploymentOutcomeFields.__init__(
            self,
            status=status,
            deployment_mode=deployment_mode,
            actual_transfer_mode=actual_transfer_mode,
            limiting_constraint=limiting_constraint,
            physical_b_vram_max=physical_b_vram_max,
            configured_max_num_seqs=configured_max_num_seqs,
            feasible_b_per_dp=feasible_b_per_dp,
            requested_concurrency=requested_concurrency,
            verified_ttft_ms=verified_ttft_ms,
            verified_tpot_ms=verified_tpot_ms,
            ttft_availability=ttft_availability,
            tpot_availability=tpot_availability,
            winner_case=winner_case,
            prefill_case=prefill_case,
            decode_case=decode_case,
            capacity_receipt=capacity_receipt,
            search_coverage=search_coverage,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "status": encode(self.status),
            "deployment_mode": encode(self.deployment_mode),
            "actual_transfer_mode": encode(self.actual_transfer_mode),
            "limiting_constraint": encode(self.limiting_constraint),
            "physical_b_vram_max": encode(self.physical_b_vram_max),
            "configured_max_num_seqs": encode(self.configured_max_num_seqs),
            "feasible_b_per_dp": encode(self.feasible_b_per_dp),
            "requested_concurrency": encode(self.requested_concurrency),
            "verified_ttft_ms": encode(self.verified_ttft_ms),
            "verified_tpot_ms": encode(self.verified_tpot_ms),
            "ttft_availability": encode(self.ttft_availability),
            "tpot_availability": encode(self.tpot_availability),
            "winner_case": encode(self.winner_case),
            "prefill_case": encode(self.prefill_case),
            "decode_case": encode(self.decode_case),
            "capacity_receipt": encode(self.capacity_receipt),
            "search_coverage": encode(self.search_coverage),
        }


def _validate_pools_and_mode(contract: ScenarioContract) -> None:
    mode = contract.deployment_mode
    pools = contract.pools
    if any(not isinstance(p, PoolSpec) for p in pools):
        raise ModelingError("scenario_pools_invalid")
    if mode == "colocated":
        if contract.ready_state.present:
            raise ModelingError("colocated_forbids_ready_state_assumption")
        if contract.pd_transfer.present:
            raise ModelingError("colocated_forbids_pd_transfer_spec")
        if pools and (len(pools) != 1 or pools[0].role != "colocated"):
            raise ModelingError("colocated_requires_single_colocated_pool")
    elif mode == "pd_disaggregated":
        _validate_pd_disaggregated(contract)
    elif mode == "pd_prefill":
        if contract.sla.tpot_ms.present or contract.sla.itl_ms.present:
            raise ModelingError(
                "pd_prefill_rejects_decode_sla:tpot_ms and itl_ms are not measurable at pd_prefill boundary"
            )
        if not contract.sla.ttft_ms.present and contract.deployment_mode_origin != "serving_pool":
            raise ModelingError("pd_prefill_requires_ttft_slo_ms")
        if contract.ready_state.present:
            raise ModelingError("pd_prefill_forbids_ready_state_assumption")
        if pools and (len(pools) != 1 or pools[0].role != "prefill"):
            raise ModelingError("pd_prefill_requires_single_prefill_pool")
    elif mode == "pd_decode":
        if not contract.ready_state.present:
            raise ModelingError(
                "pd_decode_requires_ready_state_assumption: specify ReadyStateAssumption(source, context_tokens, layout)"
            )
        if contract.sla.ttft_ms.present:
            raise ModelingError(
                "pd_decode_ttft_unavailable: prompt-arrival ttft_ms is unavailable in pd_decode mode (must be None)"
            )
        if pools and (len(pools) != 1 or pools[0].role != "decode"):
            raise ModelingError("pd_decode_requires_single_decode_pool")


def _validate_pd_disaggregated(contract: ScenarioContract) -> None:
    pools = contract.pools
    transfer_slot = (contract.pd_transfer if contract.pd_transfer.present
                     else contract.lowering_plan.scheduling.pd_kv_transfer)
    if not transfer_slot.present:
        raise ModelingError(
            "pd_disaggregated_requires_transfer_spec: provide PdKvTransferSpec (blocking or layerwise_overlap)"
        )
    if pools:
        p_pools = [p for p in pools if p.role == "prefill"]
        d_pools = [p for p in pools if p.role == "decode"]
        if len(pools) != 2 or len(p_pools) != 1 or len(d_pools) != 1:
            raise ModelingError(
                "pd_disaggregated_requires_disjoint_p_and_d_pools: expected exactly one prefill and one decode pool"
            )
        p_pool, d_pool = p_pools[0], d_pools[0]
        if p_pool.device_ids and d_pool.device_ids and (set(p_pool.device_ids) & set(d_pool.device_ids)):
            raise ModelingError("pd_disaggregated_pools_must_be_physically_disjoint")
        if contract.num_devices.present and (p_pool.num_devices + d_pool.num_devices) > contract.num_devices.value:
            raise ModelingError("pd_disaggregated_pools_exceed_num_devices")
    elif not (contract.allow_solver_pd_split and contract.num_devices.present and contract.num_devices.value >= MIN_DISAGGREGATED_DEVICES):
        raise ModelingError(
            "pd_disaggregated_requires_pools_or_split_budget: provide two disjoint P/D PoolSpec entries "
            "or set allow_solver_pd_split=True with num_devices >= 2"
        )
    transfer = transfer_slot.value
    for edge in transfer.layer_edges:
        if edge.source_abi_key != edge.dest_abi_key and not (edge.requires_repack or transfer.conversion_required):
            raise ModelingError(
                f"pd_disaggregated_incompatible_role_abi:layer={edge.native_layer}:"
                f"{edge.source_abi_key}!={edge.dest_abi_key}"
            )


def _validate_domain_and_modes(contract: ScenarioContract) -> None:
    if contract.workload_domain not in WORKLOAD_DOMAINS:
        raise ModelingError(f"scenario_workload_domain_invalid:{contract.workload_domain!r}")
    if contract.work_unit_kind not in WORK_UNIT_KINDS:
        raise ModelingError(f"scenario_work_unit_invalid:{contract.work_unit_kind!r}")
    allowed_units = DOMAIN_WORK_UNITS[contract.workload_domain]
    if contract.work_unit_kind not in allowed_units:
        raise ModelingError(
            f"workload_domain_work_unit_mismatch:domain={contract.workload_domain}:"
            f"work_unit={contract.work_unit_kind}:allowed={sorted(allowed_units)}"
        )
    if contract.workload_domain == "diffusion" and contract.quant_plan.kv_cache_abi:
        raise ModelingError("diffusion_forbids_llm_kv_cache_abi")
    if contract.optimization_mode not in OPTIMIZATION_MODES:
        raise ModelingError(f"scenario_optimization_mode_invalid:{contract.optimization_mode!r}")
    if contract.execution_stage not in EXECUTION_STAGES:
        raise ModelingError(f"scenario_execution_stage_invalid:{contract.execution_stage!r}")
    plan = contract.lowering_plan
    if contract.optimization_mode == "simulation":
        if not plan.allowed_rewrite_classes.issubset(SIMULATION_ALLOWED_READINESS):
            raise ModelingError(
                f"simulation_mode_forbids_non_shipping_rewrites:{sorted(plan.allowed_rewrite_classes)}"
            )
        if any(track != "config" for track in plan.allowed_rewrite_tracks):
            raise ModelingError(
                f"simulation_mode_allows_config_track_only:{plan.allowed_rewrite_tracks!r}"
            )
    if contract.execution_stage in {"config_only", "framework_rewrite"}:
        stages = canonical_comparison_stages(contract.optimization_mode, include_proposed_pr=True)
        stage = next((item for item in stages if item.stage == contract.execution_stage), None)
        if stage is None:
            raise ModelingError(f"scenario_execution_stage_unavailable:{contract.execution_stage}")
        if not plan.allowed_rewrite_classes.issubset(stage.allowed_readiness):
            raise ModelingError(
                f"{stage.stage}_stage_forbids_new_kernels:{sorted(plan.allowed_rewrite_classes)}"
            )
        if not set(plan.allowed_rewrite_tracks).issubset(stage.allowed_rewrite_tracks):
            raise ModelingError(f"{stage.stage}_stage_forbids_rewrite_tracks:{plan.allowed_rewrite_tracks!r}")
        if plan.allowed_framework_rewrites and "framework" not in stage.allowed_rewrite_tracks:
            raise ModelingError(f"{stage.stage}_stage_forbids_framework_rewrites")
    aux = contract.model.auxiliary.value if contract.model.auxiliary.present else None
    attached_drafts = tuple(d for d in (aux.mtp.value if aux.mtp.present else None, aux.dspark.value if aux.dspark.present else None) if d is not None) if aux else ()
    has_synthetic_draft = any(d.is_synthetic for d in attached_drafts)
    if has_synthetic_draft and contract.optimization_mode != "modeling":
        raise ModelingError(
            "simulation_mode_forbids_synthetic_gqa_draft:"
            "actual_deployment_requires_real_speculative_checkpoint"
        )
    if has_synthetic_draft and (
        not contract.speculative_policy.present or not contract.speculative_policy.value.allow_synthetic_gqa
    ):
        raise ModelingError("scenario_synthetic_draft_requires_policy_opt_in")
    policy = contract.speculative_policy.value if contract.speculative_policy.present else None
    if policy is not None:
        if not isinstance(policy, SpeculativeWorkloadPolicy):
            raise ModelingError("scenario_speculative_policy_invalid")
        if policy.allow_synthetic_gqa:
            if contract.optimization_mode != "modeling":
                raise ModelingError(
                    "simulation_mode_forbids_synthetic_gqa_draft:"
                    "actual_deployment_requires_real_speculative_checkpoint"
                )
            if policy.synthetic_draft_provenance != SYNTHETIC_EAGLE3_GQA_PROVENANCE:
                raise ModelingError(
                    f"synthetic_gqa_requires_explicit_provenance:"
                    f"{policy.synthetic_draft_provenance!r}"
                )
        can_synthesize_gqa = (
            policy.allow_synthetic_gqa
            and contract.model.attention == "gqa"
            and policy.spec_method == "eagle3"
        )
        if (
            policy.num_speculative_tokens
            and policy.spec_method not in {"ngram", "ngram_gpu"}
            and not attached_drafts
            and not can_synthesize_gqa
        ):
            raise ModelingError(
                f"speculative_contract_missing_real_draft_spec:method={policy.spec_method}:mode={contract.optimization_mode}"
            )


def validate_scenario_contract(contract: ScenarioContract) -> None:
    """Enforce every cross-field invariant on ``ScenarioContract``."""
    if not isinstance(contract, ScenarioContract):
        raise ModelingError("scenario_contract_type_invalid")
    validate_deployment_mode(contract.deployment_mode)
    if contract.deployment_mode_origin not in DEPLOYMENT_MODE_ORIGINS:
        raise ModelingError(f"scenario_deployment_origin_invalid:{contract.deployment_mode_origin!r}")
    if contract.stack_track not in STACK_TRACKS:
        raise ModelingError(f"scenario_stack_track_invalid:{contract.stack_track!r}")
    if contract.vision_accounting not in VISION_ACCOUNTING_SCOPES:
        raise ModelingError(f"scenario_vision_accounting_invalid:{contract.vision_accounting!r}")
    if not isinstance(contract.stack_id, str) or not contract.stack_id.strip():
        raise ModelingError("scenario_stack_id_required")
    if contract.stack_options.stack_id != contract.stack_id:
        raise ModelingError("scenario_stack_options_id_mismatch")
    if contract.quant_plan.stack_id != contract.stack_id:
        raise ModelingError("scenario_quant_plan_stack_id_mismatch")
    if contract.lowering_plan.stack_id != contract.stack_id:
        raise ModelingError("scenario_lowering_plan_stack_id_mismatch")
    ckpt_digest = contract.checkpoint.digest()
    if contract.quant_plan.checkpoint_digest and contract.quant_plan.checkpoint_digest != ckpt_digest:
        raise ModelingError("scenario_quant_plan_checkpoint_digest_mismatch")
    if contract.num_devices.present:
        _int_val(contract.num_devices.value, "scenario_num_devices_invalid", minimum=POSITIVE)
    _validate_domain_and_modes(contract)
    _validate_pools_and_mode(contract)


def _check_stack_capability(
    cap: StackCapabilitySpec,
    *,
    domain: WorkloadDomain,
    work_unit: Slot[WorkUnitKind],
    required_phases: Sequence[str],
    hardware_backend: Slot[str],
    checkpoint_format: Slot[str],
    track: Slot[StackTrack],
    required_recipes: Sequence[str],
) -> Slot[str]:
    if not cap.supports_domain(domain):
        return Slot.of(
            f"stack_domain_mismatch:stack={cap.stack_id}:domain={domain}:"
            f"supported_domains={cap.supported_domains}"
        )
    if work_unit.present and not cap.supports_work_unit(work_unit.value):
        return Slot.of(
            f"stack_work_unit_mismatch:stack={cap.stack_id}:work_unit={work_unit.value}:"
            f"supported_work_units={cap.supported_work_units}"
        )
    missing_phases = [p for p in required_phases if p not in cap.supported_phases]
    if missing_phases:
        return Slot.of(f"stack_phase_unsupported:stack={cap.stack_id}:missing={missing_phases}")
    if (backend := hardware_backend.value_or("")) and backend.lower() not in cap.supported_hardware_backends:
        return Slot.of(f"stack_hardware_unsupported:stack={cap.stack_id}:backend={hardware_backend.value}")
    if (checkpoint := checkpoint_format.value_or("")) and checkpoint not in cap.supported_checkpoint_formats:
        return Slot.of(f"stack_checkpoint_format_unsupported:stack={cap.stack_id}:format={checkpoint_format.value}")
    if track.present and track.value not in cap.supported_tracks:
        return Slot.of(f"stack_track_unsupported:stack={cap.stack_id}:track={track.value}")
    missing_recipes = [r for r in required_recipes if r not in cap.supported_recipe_ids]
    if missing_recipes:
        return Slot.of(f"stack_recipes_unsupported:stack={cap.stack_id}:missing={missing_recipes}")
    return EMPTY_SLOT


def resolve_default_stack_for_domain(
    domain: WorkloadDomain,
    *,
    work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
    available_stacks: Sequence[StackCapabilitySpec] = (),
    requested_stack: Slot[str] = EMPTY_SLOT,
    domain_defaults: Slot[Mapping[WorkloadDomain, str]] = EMPTY_SLOT,
    required_phases: Sequence[str] = (),
    hardware_backend: Slot[str] = EMPTY_SLOT,
    checkpoint_format: Slot[str] = EMPTY_SLOT,
    track: Slot[StackTrack] = EMPTY_SLOT,
    required_recipes: Sequence[str] = (),
) -> str:
    """Resolve and capability-check a runtime stack ID for ``domain`` without vendor hardcoding."""
    if domain not in WORKLOAD_DOMAINS:
        raise ModelingError(f"workload_domain_invalid:{domain!r}")
    if work_unit.present:
        if work_unit.value not in WORK_UNIT_KINDS:
            raise ModelingError(f"work_unit_kind_invalid:{work_unit.value!r}")
        if work_unit.value not in DOMAIN_WORK_UNITS[domain]:
            raise ModelingError(
                f"workload_domain_work_unit_mismatch:domain={domain}:work_unit={work_unit.value}"
            )
    by_id = {cap.stack_id: cap for cap in available_stacks}
    def check(capability: StackCapabilitySpec) -> Slot[str]:
        return _check_stack_capability(
            capability, domain=domain, work_unit=work_unit, required_phases=required_phases,
            hardware_backend=hardware_backend, checkpoint_format=checkpoint_format,
            track=track, required_recipes=required_recipes,
        )

    if requested_stack.present:
        req = _req_str(requested_stack.value, "requested_stack_invalid")
        if by_id:
            if req not in by_id:
                raise ModelingError(f"stack_not_registered:{req}:available={sorted(by_id)}")
            if (err := check(by_id[req])).present:
                raise ModelingError(err.value)
        return req
    preferred = domain_defaults.value.get(domain) if domain_defaults.present else None
    if preferred is not None:
        if by_id:
            if preferred not in by_id:
                raise ModelingError(f"default_stack_not_registered:{preferred}:domain={domain}")
            if (err := check(by_id[preferred])).present:
                raise ModelingError(err.value)
        return preferred
    for cap in available_stacks:
        if not check(cap).present:
            return cap.stack_id
    raise ModelingError(
        f"no_compatible_stack_for_domain:domain={domain}:work_unit={(work_unit.value if work_unit.present else None)}:"
        f"available={[cap.stack_id for cap in available_stacks]}"
    )


BoundScope = Literal["current_op", "global_pre_lowering"]
BOUND_SCOPES = frozenset(literal_names(BoundScope))
EngineeringAttributionCategory = Literal["tune", "framework_integration", "extend_abi", "new_op", "unresolved"]
ENGINEERING_ATTRIBUTION_CATEGORIES = frozenset(literal_names(EngineeringAttributionCategory))

@dataclass(frozen=True, slots=True)
class _EngineeringAttributionRecordFields:
    region_id: str
    category: EngineeringAttributionCategory
    attributed_gain_ns: int
    abi_query_key: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True, init=False)
class EngineeringAttributionRecord(_EngineeringAttributionRecordFields):
    """One-way read-only post-witness ABI engineering attribution entry."""

    def __init__(
        self,
        region_id: str,
        category: EngineeringAttributionCategory,
        attributed_gain_ns: int,
        abi_query_key: str = '',
        detail: str = '',
    ) -> None:
        region_id = _req_str(region_id, "attribution_region_id_required")
        if category not in ENGINEERING_ATTRIBUTION_CATEGORIES or not isinstance(abi_query_key, str) or not isinstance(detail, str):
            raise ModelingError(f"attribution_field_invalid:{category!r}")
        attributed_gain_ns = _int_val(attributed_gain_ns, "attribution_gain_invalid", minimum=NONNEGATIVE)
        _EngineeringAttributionRecordFields.__init__(
            self,
            region_id=region_id,
            category=category,
            attributed_gain_ns=attributed_gain_ns,
            abi_query_key=abi_query_key,
            detail=detail,
        )

@dataclass(frozen=True, slots=True)
class _DualTrackBoundSummaryFields:
    t_sim_ns: int
    l_global_ns: int
    l_cur_ship_ns: int
    l_cur_fused_ns: int
    u_cur_ns: int
    u_fused_ns: int
    t_obs_ns: Metric[int] = Metric.unobserved()
    bound_scope: BoundScope = "global_pre_lowering"
    attributions: tuple[EngineeringAttributionRecord, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class DualTrackBoundSummary(_DualTrackBoundSummaryFields):
    """Separated pre-lowering, current-op, witness, and observed bounds (zero clamping)."""

    def __init__(
        self,
        t_sim_ns: int,
        l_global_ns: int,
        l_cur_ship_ns: int,
        l_cur_fused_ns: int,
        u_cur_ns: int,
        u_fused_ns: int,
        t_obs_ns: Metric[int] = _UNOBSERVED_INT,
        bound_scope: BoundScope = 'global_pre_lowering',
        attributions: tuple[EngineeringAttributionRecord, ...] = (),
    ) -> None:
        _int_val(t_sim_ns, "dual_track_t_sim_ns_invalid", minimum=NONNEGATIVE)
        _int_val(l_global_ns, "dual_track_l_global_ns_invalid", minimum=NONNEGATIVE)
        _int_val(l_cur_ship_ns, "dual_track_l_cur_ship_ns_invalid", minimum=NONNEGATIVE)
        _int_val(l_cur_fused_ns, "dual_track_l_cur_fused_ns_invalid", minimum=NONNEGATIVE)
        _int_val(u_cur_ns, "dual_track_u_cur_ns_invalid", minimum=NONNEGATIVE)
        _int_val(u_fused_ns, "dual_track_u_fused_ns_invalid", minimum=NONNEGATIVE)
        if t_obs_ns.status == "present":
            _int_val(t_obs_ns.value, "dual_track_t_obs_ns_invalid", minimum=NONNEGATIVE)
        attrs = tuple(attributions)
        if bound_scope not in BOUND_SCOPES or any(not isinstance(item, EngineeringAttributionRecord) for item in attrs):
            raise ModelingError(f"dual_track_contract_invalid:{bound_scope!r}")
        attributions = attrs
        if not (l_global_ns <= l_cur_ship_ns <= u_cur_ns <= t_sim_ns):
            raise ModelingError("dual_track_left_chain_violated")
        if not (l_global_ns <= l_cur_fused_ns <= u_fused_ns <= u_cur_ns):
            raise ModelingError("dual_track_right_chain_violated")
        if sum(item.attributed_gain_ns for item in attrs) != t_sim_ns - u_fused_ns:
            raise ModelingError("dual_track_attribution_conservation_violated")
        _DualTrackBoundSummaryFields.__init__(
            self,
            t_sim_ns=t_sim_ns,
            l_global_ns=l_global_ns,
            l_cur_ship_ns=l_cur_ship_ns,
            l_cur_fused_ns=l_cur_fused_ns,
            u_cur_ns=u_cur_ns,
            u_fused_ns=u_fused_ns,
            t_obs_ns=t_obs_ns,
            bound_scope=bound_scope,
            attributions=attributions,
        )
    @property
    def gap_global_ns(self) -> int: return self.t_sim_ns - self.l_global_ns
    @property
    def gap_cur_op_ns(self) -> int: return self.t_sim_ns - self.l_cur_ship_ns
    @property
    def gap_witness_fused_ns(self) -> int: return self.t_sim_ns - self.u_fused_ns
    @property
    def gap_sim_vs_obs_ns(self) -> Metric[int]:
        if self.t_obs_ns.status == "present":
            return Metric.present(self.t_obs_ns.value - self.t_sim_ns)
        return Metric(self.t_obs_ns.status, ())
    @property
    def fusion_breakthrough_ns(self) -> int: return max(0, self.l_cur_ship_ns - self.u_fused_ns)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "t_sim_ns": encode(self.t_sim_ns),
            "l_global_ns": encode(self.l_global_ns),
            "l_cur_ship_ns": encode(self.l_cur_ship_ns),
            "l_cur_fused_ns": encode(self.l_cur_fused_ns),
            "u_cur_ns": encode(self.u_cur_ns),
            "u_fused_ns": encode(self.u_fused_ns),
            "t_obs_ns": encode(self.t_obs_ns),
            "bound_scope": encode(self.bound_scope),
            "attributions": encode(self.attributions),
        }


_MLA_ATTENTION_KINDS = frozenset({"mla", "mla_dsa", "dsa"})
_WINDOW_FALLBACK_ATTENTION_KINDS = frozenset({"mla", "mla_dsa", "dsa", "swa"})


@dataclass(frozen=True, slots=True)
class _PhysicalFeasibilityVerdictFields:
    feasible: bool
    reason_code: str = ""
    detail: str = ""
    required_sram_bytes: int = 0
    available_sram_bytes: int = 0


@dataclass(frozen=True, slots=True, init=False)
class PhysicalFeasibilityVerdict(_PhysicalFeasibilityVerdictFields):
    """Pure hardware physical feasibility verdict (zero software-ABI checks, zero SRAM clamping)."""

    def __init__(
        self,
        feasible: bool,
        reason_code: str = '',
        detail: str = '',
        required_sram_bytes: int = 0,
        available_sram_bytes: int = 0,
    ) -> None:
        if not isinstance(feasible, bool):
            raise ValueError(f"physical_feasibility_feasible_must_be_bool:{type(feasible).__name__}")
        if not isinstance(reason_code, str) or not isinstance(detail, str):
            raise ValueError("physical_feasibility_text_fields_must_be_str")
        req = _int_val(required_sram_bytes, "physical_feasibility_required_sram_invalid", minimum=NONNEGATIVE)
        avail = _int_val(available_sram_bytes, "physical_feasibility_available_sram_invalid", minimum=NONNEGATIVE)
        required_sram_bytes = req
        available_sram_bytes = avail
        if avail > 0 and req > avail and feasible:
            raise ValueError("physical_feasibility_sram_overflow_must_be_infeasible")
        _PhysicalFeasibilityVerdictFields.__init__(
            self,
            feasible=feasible,
            reason_code=reason_code,
            detail=detail,
            required_sram_bytes=required_sram_bytes,
            available_sram_bytes=available_sram_bytes,
        )


@dataclass(frozen=True, slots=True)
class _ResolvedLayerGeometryFields:
    layer_index: int
    attention_type: str
    ffn_type: str
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    local_q_heads: int
    local_kv_heads: int
    head_dim: int
    v_head_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    intermediate_size: int
    moe_intermediate_size: int
    num_routed_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    sliding_window: int
    tp: int
    ep: int
    dp: int
    pp: int
    dcp: int
    pcp: int


@dataclass(frozen=True, slots=True, init=False)
class ResolvedLayerGeometry(_ResolvedLayerGeometryFields):
    """Single-source normalized layer geometry derived from ``ModelSpec``, ``LayerPlan``, and ``ParallelSpec``."""

    def __init__(
        self,
        layer_index: int,
        attention_type: str,
        ffn_type: str,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        local_q_heads: int,
        local_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        qk_nope_head_dim: int,
        intermediate_size: int,
        moe_intermediate_size: int,
        num_routed_experts: int,
        num_experts_per_tok: int,
        num_shared_experts: int,
        shared_expert_intermediate_size: int,
        linear_num_key_heads: int,
        linear_num_value_heads: int,
        linear_key_head_dim: int,
        linear_value_head_dim: int,
        linear_conv_kernel_dim: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        sliding_window: int,
        tp: int,
        ep: int,
        dp: int,
        pp: int,
        dcp: int,
        pcp: int,
    ) -> None:
        attention_type = _req_str(attention_type, "layer_geometry_attention_required")
        ffn_type = _req_str(ffn_type, "layer_geometry_ffn_required")
        _int_val(layer_index, "layer_geometry_layer_index_invalid", minimum=NONNEGATIVE)
        _int_val(hidden_size, "layer_geometry_hidden_size_invalid", minimum=NONNEGATIVE)
        _int_val(num_heads, "layer_geometry_num_heads_invalid", minimum=NONNEGATIVE)
        _int_val(num_kv_heads, "layer_geometry_num_kv_heads_invalid", minimum=NONNEGATIVE)
        _int_val(local_q_heads, "layer_geometry_local_q_heads_invalid", minimum=NONNEGATIVE)
        _int_val(local_kv_heads, "layer_geometry_local_kv_heads_invalid", minimum=NONNEGATIVE)
        _int_val(head_dim, "layer_geometry_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(v_head_dim, "layer_geometry_v_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(q_lora_rank, "layer_geometry_q_lora_rank_invalid", minimum=NONNEGATIVE)
        _int_val(kv_lora_rank, "layer_geometry_kv_lora_rank_invalid", minimum=NONNEGATIVE)
        _int_val(qk_rope_head_dim, "layer_geometry_qk_rope_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(qk_nope_head_dim, "layer_geometry_qk_nope_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(intermediate_size, "layer_geometry_intermediate_size_invalid", minimum=NONNEGATIVE)
        _int_val(moe_intermediate_size, "layer_geometry_moe_intermediate_size_invalid", minimum=NONNEGATIVE)
        _int_val(num_routed_experts, "layer_geometry_num_routed_experts_invalid", minimum=NONNEGATIVE)
        _int_val(num_experts_per_tok, "layer_geometry_num_experts_per_tok_invalid", minimum=NONNEGATIVE)
        _int_val(num_shared_experts, "layer_geometry_num_shared_experts_invalid", minimum=NONNEGATIVE)
        _int_val(shared_expert_intermediate_size, "layer_geometry_shared_expert_intermediate_size_invalid", minimum=NONNEGATIVE)
        _int_val(linear_num_key_heads, "layer_geometry_linear_num_key_heads_invalid", minimum=NONNEGATIVE)
        _int_val(linear_num_value_heads, "layer_geometry_linear_num_value_heads_invalid", minimum=NONNEGATIVE)
        _int_val(linear_key_head_dim, "layer_geometry_linear_key_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(linear_value_head_dim, "layer_geometry_linear_value_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(linear_conv_kernel_dim, "layer_geometry_linear_conv_kernel_dim_invalid", minimum=NONNEGATIVE)
        _int_val(index_n_heads, "layer_geometry_index_n_heads_invalid", minimum=NONNEGATIVE)
        _int_val(index_head_dim, "layer_geometry_index_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(index_topk, "layer_geometry_index_topk_invalid", minimum=NONNEGATIVE)
        _int_val(sliding_window, "layer_geometry_sliding_window_invalid", minimum=NONNEGATIVE)
        _int_val(tp, "layer_geometry_tp_invalid", minimum=POSITIVE)
        _int_val(ep, "layer_geometry_ep_invalid", minimum=POSITIVE)
        _int_val(dp, "layer_geometry_dp_invalid", minimum=POSITIVE)
        _int_val(pp, "layer_geometry_pp_invalid", minimum=POSITIVE)
        _int_val(dcp, "layer_geometry_dcp_invalid", minimum=POSITIVE)
        _int_val(pcp, "layer_geometry_pcp_invalid", minimum=POSITIVE)
        _ResolvedLayerGeometryFields.__init__(
            self,
            layer_index=layer_index,
            attention_type=attention_type,
            ffn_type=ffn_type,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            local_q_heads=local_q_heads,
            local_kv_heads=local_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            qk_nope_head_dim=qk_nope_head_dim,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            num_routed_experts=num_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            num_shared_experts=num_shared_experts,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            linear_conv_kernel_dim=linear_conv_kernel_dim,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            sliding_window=sliding_window,
            tp=tp,
            ep=ep,
            dp=dp,
            pp=pp,
            dcp=dcp,
            pcp=pcp,
        )


def _find_layer_plan(model: ModelSpec, layer_idx: int) -> Slot[LayerPlan]:
    plans = model.layer_plans
    if not plans:
        if model.layers > 0 and layer_idx >= model.layers:
            raise ModelingError(f"layer_index_out_of_range:{layer_idx}:layers={model.layers}")
        return EMPTY_SLOT
    if layer_idx < len(plans) and plans[layer_idx].index == layer_idx:
        return Slot.of(plans[layer_idx])
    for plan in plans:
        if plan.index == layer_idx:
            return Slot.of(plan)
    raise ModelingError(f"layer_index_out_of_range:{layer_idx}:plans={len(plans)}")


def resolve_layer_geometry(
    model: ModelSpec,
    parallel: ParallelSpec,
    layer_idx: int,
) -> ResolvedLayerGeometry:
    """Resolve authoritative per-layer geometry from ``ModelSpec`` and ``ParallelSpec``."""
    idx = _int_val(layer_idx, "layer_geometry_index_invalid", minimum=NONNEGATIVE)
    lp = layer_slot.value if (layer_slot := _find_layer_plan(model, idx)).present else None
    attention_type = str((lp.attention if lp is not None and lp.attention else model.attention) or "gqa").strip().lower()
    ffn_type = str((lp.ffn if lp is not None and lp.ffn else model.ffn) or "dense").strip().lower()

    tp = max(1, int(parallel.tp))
    ep = max(1, int(parallel.ep))
    dp = max(1, int(parallel.dp))
    pp = max(1, int(parallel.pp))
    dcp = max(1, int(parallel.dcp))
    pcp = max(1, int(parallel.pcp))

    use_mla_fallback = model.mla.present and (lp is None or attention_type in _MLA_ATTENTION_KINDS)
    mla = (model.mla.value if model.mla.present else None) if use_mla_fallback else None
    q_lora_rank = int(lp.q_lora_rank) if (lp is not None and lp.q_lora_rank > 0) else (int(mla.q_lora_rank) if mla is not None else 0)
    kv_lora_rank = int(lp.kv_lora_rank) if (lp is not None and lp.kv_lora_rank > 0) else (int(mla.kv_lora_rank) if mla is not None else 0)
    qk_nope_head_dim = int(lp.qk_nope_head_dim) if (lp is not None and lp.qk_nope_head_dim > 0) else (int(mla.qk_nope_head_dim) if mla is not None else 0)
    qk_rope_head_dim = int(lp.qk_rope_head_dim) if (lp is not None and lp.qk_rope_head_dim > 0) else (int(mla.qk_rope_head_dim) if mla is not None else 0)

    num_heads = int(lp.num_heads) if (lp is not None and lp.num_heads > 0) else int(model.num_heads)
    num_kv_heads = int(lp.num_kv_heads) if (lp is not None and lp.num_kv_heads > 0) else int(model.num_kv_heads or num_heads)
    loc_q_heads = local_query_heads(num_heads, tp) if num_heads > 0 else 0
    loc_kv_heads = local_kv_heads(num_kv_heads, tp) if num_kv_heads > 0 else 0

    lin_kh = int(lp.linear_key_heads or lp.linear_heads or 0) if lp is not None else 0
    lin_vh = int(lp.linear_value_heads or lp.linear_heads or 0) if lp is not None else 0
    lin_vd = int(lp.linear_head_dim or 0) if lp is not None else 0
    lin_kd = int(lp.linear_key_head_dim or lp.linear_head_dim or 0) if lp is not None else 0
    lin_conv = int(lp.conv_kernel or 0) if lp is not None else 0

    head_dim = int(lp.head_dim) if (lp is not None and lp.head_dim > 0) else 0
    if head_dim <= 0:
        if attention_type in _MLA_ATTENTION_KINDS and (qk_nope_head_dim + qk_rope_head_dim) > 0:
            head_dim = qk_nope_head_dim + qk_rope_head_dim
        elif model.head_dim > 0:
            head_dim = int(model.head_dim)
        elif lin_kd > 0:
            head_dim = lin_kd

    if lp is not None and lp.v_head_dim > 0:
        v_head_dim = int(lp.v_head_dim)
    elif mla is not None and mla.v_head_dim > 0:
        v_head_dim = int(mla.v_head_dim)
    else:
        v_head_dim = head_dim

    intermediate_size = int(lp.intermediate_size) if (lp is not None and lp.intermediate_size > 0) else int(model.intermediate_size)
    if ffn_type == "moe":
        moe_inter = int(lp.moe_intermediate_size) if (lp is not None and lp.moe_intermediate_size > 0) else int(model.moe_intermediate_size or model.intermediate_size)
        routed_experts = int(lp.num_experts) if (lp is not None and lp.num_experts > 0) else int(model.num_experts)
        experts_per_tok = int(lp.top_k) if (lp is not None and lp.top_k > 0) else int(model.top_k)
        shared_experts = int(lp.num_shared_experts) if (lp is not None and lp.num_shared_experts > 0) else int(model.num_shared_experts)
        lp_shared_inter = int(lp.shared_intermediate_size) if lp is not None else 0
        if lp_shared_inter > 0:
            shared_inter = lp_shared_inter
        elif shared_experts > 0:
            shared_inter = shared_experts * (moe_inter or intermediate_size)
        else:
            shared_inter = 0
    else:
        moe_inter = 0
        routed_experts = 0
        experts_per_tok = 0
        shared_experts = 0
        shared_inter = 0

    idx_mla = mla if lp is None or lp.indexer else None
    index_n_heads = int(lp.index_heads) if (lp is not None and lp.index_heads > 0) else (int(idx_mla.index_n_heads) if idx_mla is not None else 0)
    index_head_dim = int(lp.index_dim) if (lp is not None and lp.index_dim > 0) else (int(idx_mla.index_head_dim) if idx_mla is not None else 0)
    index_topk = int(lp.index_topk) if (lp is not None and lp.index_topk > 0) else (int(idx_mla.index_topk) if idx_mla is not None else 0)
    sliding_window = int(lp.window) if (lp is not None and lp.window > 0) else (
        int(model.mla.value.sliding_window)
        if (model.mla.present and (lp is None or attention_type in _WINDOW_FALLBACK_ATTENTION_KINDS))
        else 0
    )

    return ResolvedLayerGeometry(
        layer_index=idx,
        attention_type=attention_type,
        ffn_type=ffn_type,
        hidden_size=int(model.hidden_size),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        local_q_heads=loc_q_heads,
        local_kv_heads=loc_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        intermediate_size=intermediate_size,
        moe_intermediate_size=moe_inter,
        num_routed_experts=routed_experts,
        num_experts_per_tok=experts_per_tok,
        num_shared_experts=shared_experts,
        shared_expert_intermediate_size=shared_inter,
        linear_num_key_heads=lin_kh,
        linear_num_value_heads=lin_vh,
        linear_key_head_dim=lin_kd,
        linear_value_head_dim=lin_vd,
        linear_conv_kernel_dim=lin_conv,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        sliding_window=sliding_window,
        tp=tp,
        ep=ep,
        dp=dp,
        pp=pp,
        dcp=dcp,
        pcp=pcp,
    )


__all__ = [
    "BOUND_SCOPES",
    "CO_DESIGN_KINDS",
    "DEPLOYMENT_MODES",
    "DEPLOYMENT_MODE_LIST_TEXT",
    "DEPLOYMENT_MODE_ORIGINS",
    "DOMAIN_WORK_UNITS",
    "ENGINEERING_ATTRIBUTION_CATEGORIES",
    "EXECUTION_STAGES",
    "OFFLOAD_SOURCE_TIERS",
    "OFFLOAD_TRANSFER_ENGINES",
    "OPTIMIZATION_MODES",
    "OUTCOME_STATUSES",
    "POOL_ROLES",
    "READY_STATE_SOURCES",
    "SIMULATION_ALLOWED_READINESS",
    "SPACE_TIME_MECHANISMS",
    "STAGE_OWNERS",
    "VISION_ACCOUNTING_SCOPES",
    "BoundScope",
    "CoDesignKind",
    "CoDesignOpportunity",
    "ComparisonStageSpec",
    "ConcurrencyLimits",
    "CrossHwOffloadSpec",
    "DeploymentMode",
    "DeploymentModeOrigin",
    "DeploymentOutcome",
    "DualTrackBoundSummary",
    "EngineeringAttributionCategory",
    "EngineeringAttributionRecord",
    "ExecutionStage",
    "MegaFusionBound",
    "OffloadSourceTier",
    "OffloadTransferEngine",
    "OptimizationMode",
    "OutcomeStatus",
    "PhysicalFeasibilityVerdict",
    "PoolRole",
    "PoolSpec",
    "ReadyStateAssumption",
    "ReadyStateSource",
    "ResolvedLayerGeometry",
    "SLAContract",
    "ScenarioContract",
    "SpaceTimeDirection",
    "SpaceTimeMechanism",
    "SpaceTimeTradeoffSpec",
    "StageOwner",
    "VisionAccountingScope",
    "canonical_comparison_stages",
    "resolve_default_stack_for_domain",
    "resolve_layer_geometry",
    "validate_deployment_mode",
    "validate_scenario_contract",
]


def missing_scenario_error(fields: Sequence[str]) -> ModelingError:
    """Canonical Domain-1 fail-fast error for omitted user scenario inputs."""
    ordered = ",".join(str(field) for field in fields)
    return ModelingError(
        f"missing_required_scenario_fields:{ordered} — specify explicitly or ask the user"
    )


HBM_WALL_UTIL_PCT = 88.0


LATENCY_WALL_FREE_GIB = 8.0


SLA_SLACK_WALL_MS = 3.0


SLA_NEAR_BOUND_RATIO = 0.92


@dataclass(frozen=True, slots=True)
class MacroWallTrigger:
    """Macro deployment wall classification for space-time trade-off guidance."""

    wall_kind: Literal["HBM_CAPACITY_WALL", "LATENCY_WALL", "BALANCED"]
    tpot_ms: float
    tpot_slo_ms: float
    sla_slack_ms: float
    hbm_headroom_gib: float
    hbm_utilization_pct: float
    tradeoff_direction: str
    recommended_actions: tuple[str, ...]

    def to_dict(self) -> JsonObject:
        return {
            "wall_kind": self.wall_kind,
            "tpot_ms": round(float(self.tpot_ms), 3),
            "tpot_slo_ms": round(float(self.tpot_slo_ms), 3),
            "sla_slack_ms": round(float(self.sla_slack_ms), 3),
            "hbm_headroom_gib": round(float(self.hbm_headroom_gib), 2),
            "hbm_utilization_pct": round(float(self.hbm_utilization_pct), 1),
            "tradeoff_direction": self.tradeoff_direction,
            "recommended_actions": [action for action in self.recommended_actions],
        }


def evaluate_macro_wall_trigger(
    *,
    tpot_ms: float,
    tpot_slo_ms: float,
    hbm_used_bytes: float,
    hbm_usable_bytes: float,
    hbm_headroom_bytes: float,
) -> MacroWallTrigger:
    """Classify the active macro deployment wall for space-time trade-off guidance."""
    slo = max(float(tpot_slo_ms), 1e-6)
    slack_ms = slo - float(tpot_ms)
    util_pct = (100.0 * float(hbm_used_bytes) / float(hbm_usable_bytes)) if hbm_usable_bytes > 0.0 else 0.0
    headroom_gib = float(hbm_headroom_bytes) / float(1024 ** 3)

    if slack_ms >= SLA_SLACK_WALL_MS and util_pct >= HBM_WALL_UTIL_PCT:
        return MacroWallTrigger(
            wall_kind="HBM_CAPACITY_WALL",
            tpot_ms=float(tpot_ms),
            tpot_slo_ms=float(tpot_slo_ms),
            sla_slack_ms=slack_ms,
            hbm_headroom_gib=headroom_gib,
            hbm_utilization_pct=util_pct,
            tradeoff_direction="compute_for_memory_and_offload",
            recommended_actions=(
                f"HBM 利用率 {util_pct:.1f}% 且 SLA 余量 {slack_ms:.2f} ms: "
                "优先评估存储换并发（KV 分级池化/状态压缩/并行重分配）",
            ),
        )
    if float(tpot_ms) >= slo * SLA_NEAR_BOUND_RATIO and headroom_gib >= LATENCY_WALL_FREE_GIB:
        return MacroWallTrigger(
            wall_kind="LATENCY_WALL",
            tpot_ms=float(tpot_ms),
            tpot_slo_ms=float(tpot_slo_ms),
            sla_slack_ms=slack_ms,
            hbm_headroom_gib=headroom_gib,
            hbm_utilization_pct=util_pct,
            tradeoff_direction="memory_for_compute",
            recommended_actions=(
                f"TPOT {float(tpot_ms):.2f} ms 逼近 SLA {float(tpot_slo_ms):.2f} ms "
                f"且 HBM 空余 {headroom_gib:.2f} GiB: 优先评估以存换算与片上融合降延迟",
            ),
        )
    return MacroWallTrigger(
        wall_kind="BALANCED",
        tpot_ms=float(tpot_ms),
        tpot_slo_ms=float(tpot_slo_ms),
        sla_slack_ms=slack_ms,
        hbm_headroom_gib=headroom_gib,
        hbm_utilization_pct=util_pct,
        tradeoff_direction="balanced",
        recommended_actions=(
            f"延迟 ({float(tpot_ms):.2f}/{float(tpot_slo_ms):.2f} ms) 与 HBM "
            f"({util_pct:.1f}%, 余量 {headroom_gib:.2f} GiB) 处于均衡区间",
        ),
    )
