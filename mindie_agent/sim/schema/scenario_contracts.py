# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable scenario, deployment-mode, SLA, resource-pool, and feasibility contracts.

[Role] Define the L0 scenario boundary: ``DeploymentMode``, ``PoolSpec``,
  ``ReadyStateAssumption``, ``SLAContract``, ``ConcurrencyLimits``,
  ``ScenarioContract``, ``DeploymentOutcome``, and re-export tradeoff,
  geometry, and validation contracts.
[Invariants] Explicit deployment mode required; no silent ``auto`` coercion.
[Timeouts & Locks] Pure in-memory validation and hashing; no I/O or locks.
[Side-Effect Policy] Strictly frozen dataclasses; zero input mutation.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.origin_receipt import MemoryCapacityReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Metric, Slot

from .checkpoint import CheckpointQuantMap
from .common import ModelingError
from .hardware import Hardware
from .json_wire import WireEncoder, encode_json, project_json
from .model import ModelSpec, SloSpec, WorkloadSpec
from .parallel import ParallelSpec
from .scenario_geometry import (
    BOUND_SCOPES as BOUND_SCOPES,
)
from .scenario_geometry import (
    ENGINEERING_ATTRIBUTION_CATEGORIES as ENGINEERING_ATTRIBUTION_CATEGORIES,
)
from .scenario_geometry import (
    HBM_WALL_UTIL_PCT as HBM_WALL_UTIL_PCT,
)
from .scenario_geometry import (
    LATENCY_WALL_FREE_GIB as LATENCY_WALL_FREE_GIB,
)
from .scenario_geometry import (
    SLA_NEAR_BOUND_RATIO as SLA_NEAR_BOUND_RATIO,
)
from .scenario_geometry import (
    SLA_SLACK_WALL_MS as SLA_SLACK_WALL_MS,
)
from .scenario_geometry import (
    BoundScope as BoundScope,
)
from .scenario_geometry import (
    DualTrackBoundSummary as DualTrackBoundSummary,
)
from .scenario_geometry import (
    EngineeringAttributionCategory as EngineeringAttributionCategory,
)
from .scenario_geometry import (
    EngineeringAttributionRecord as EngineeringAttributionRecord,
)
from .scenario_geometry import (
    MacroWallTrigger as MacroWallTrigger,
)
from .scenario_geometry import (
    PhysicalFeasibilityVerdict as PhysicalFeasibilityVerdict,
)
from .scenario_geometry import (
    ResolvedLayerGeometry as ResolvedLayerGeometry,
)
from .scenario_geometry import (
    evaluate_macro_wall_trigger as evaluate_macro_wall_trigger,
)
from .scenario_geometry import (
    resolve_layer_geometry as resolve_layer_geometry,
)
from .scenario_tradeoffs import (
    CO_DESIGN_KINDS as CO_DESIGN_KINDS,
)
from .scenario_tradeoffs import (
    DEPLOYMENT_MODE_LIST_TEXT as DEPLOYMENT_MODE_LIST_TEXT,
)
from .scenario_tradeoffs import (
    DEPLOYMENT_MODE_ORIGINS as DEPLOYMENT_MODE_ORIGINS,
)
from .scenario_tradeoffs import (
    DEPLOYMENT_MODES as DEPLOYMENT_MODES,
)
from .scenario_tradeoffs import (
    EXECUTION_STAGES as EXECUTION_STAGES,
)
from .scenario_tradeoffs import (
    NONNEGATIVE,
    POSITIVE,
)
from .scenario_tradeoffs import (
    OFFLOAD_SOURCE_TIERS as OFFLOAD_SOURCE_TIERS,
)
from .scenario_tradeoffs import (
    OFFLOAD_TRANSFER_ENGINES as OFFLOAD_TRANSFER_ENGINES,
)
from .scenario_tradeoffs import (
    OPTIMIZATION_MODES as OPTIMIZATION_MODES,
)
from .scenario_tradeoffs import (
    SPACE_TIME_MECHANISMS as SPACE_TIME_MECHANISMS,
)
from .scenario_tradeoffs import (
    STAGE_OWNERS as STAGE_OWNERS,
)
from .scenario_tradeoffs import (
    VISION_ACCOUNTING_SCOPES as VISION_ACCOUNTING_SCOPES,
)
from .scenario_tradeoffs import (
    CoDesignKind as CoDesignKind,
)
from .scenario_tradeoffs import (
    CoDesignOpportunity as CoDesignOpportunity,
)
from .scenario_tradeoffs import (
    ComparisonStageSpec as ComparisonStageSpec,
)
from .scenario_tradeoffs import (
    CrossHwOffloadSpec as CrossHwOffloadSpec,
)
from .scenario_tradeoffs import (
    DeploymentMode as DeploymentMode,
)
from .scenario_tradeoffs import (
    DeploymentModeOrigin as DeploymentModeOrigin,
)
from .scenario_tradeoffs import (
    ExecutionStage as ExecutionStage,
)
from .scenario_tradeoffs import (
    MegaFusionBound as MegaFusionBound,
)
from .scenario_tradeoffs import (
    OffloadSourceTier as OffloadSourceTier,
)
from .scenario_tradeoffs import (
    OffloadTransferEngine as OffloadTransferEngine,
)
from .scenario_tradeoffs import (
    OptimizationMode as OptimizationMode,
)
from .scenario_tradeoffs import (
    SpaceTimeDirection as SpaceTimeDirection,
)
from .scenario_tradeoffs import (
    SpaceTimeMechanism as SpaceTimeMechanism,
)
from .scenario_tradeoffs import (
    SpaceTimeTradeoffSpec as SpaceTimeTradeoffSpec,
)
from .scenario_tradeoffs import (
    StageOwner as StageOwner,
)
from .scenario_tradeoffs import (
    VisionAccountingScope as VisionAccountingScope,
)
from .scenario_tradeoffs import (
    canonical_comparison_stages as canonical_comparison_stages,
)
from .scenario_tradeoffs import (
    int_val as _int_val,
)
from .scenario_tradeoffs import (
    positive_float as _positive_float,
)
from .scenario_tradeoffs import (
    req_str as _req_str,
)
from .scenario_tradeoffs import (
    validate_deployment_mode as validate_deployment_mode,
)
from .scenario_tradeoffs import (
    validate_positive_slot as _validate_positive_slot,
)
from .scenario_validation import (
    DOMAIN_WORK_UNITS as DOMAIN_WORK_UNITS,
)
from .scenario_validation import (
    MIN_DISAGGREGATED_DEVICES as MIN_DISAGGREGATED_DEVICES,
)
from .scenario_validation import (
    SIMULATION_ALLOWED_READINESS as SIMULATION_ALLOWED_READINESS,
)
from .scenario_validation import (
    missing_scenario_error as missing_scenario_error,
)
from .scenario_validation import (
    resolve_default_stack_for_domain as resolve_default_stack_for_domain,
)
from .scenario_validation import (
    validate_scenario_contract as validate_scenario_contract,
)
from .stack_contracts import (
    PdKvTransferSpec,
    ResolvedStackOptions,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackTrack,
    WorkloadDomain,
    WorkUnitKind,
)
from .workload import SpeculativeWorkloadPolicy

if TYPE_CHECKING:
    from .runtime_contracts import Case

OutcomeStatus = Literal["feasible", "infeasible", "unmodeled", "budget_incomplete"]
OUTCOME_STATUSES = frozenset({"feasible", "infeasible", "unmodeled", "budget_incomplete"})

ReadyStateSource = Literal["pre_populated_hbm", "pooled_dram_restore", "pooled_ssd_restore"]
READY_STATE_SOURCES = frozenset({
    "pre_populated_hbm", "pooled_dram_restore", "pooled_ssd_restore",
})

PoolRole = Literal["colocated", "prefill", "decode"]
POOL_ROLES = frozenset({"colocated", "prefill", "decode"})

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



_DEFAULT_SLA_CONTRACT = SLAContract()
_DEFAULT_CONCURRENCY_LIMITS = ConcurrencyLimits()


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
        sla: SLAContract = _DEFAULT_SLA_CONTRACT,
        limits: ConcurrencyLimits = _DEFAULT_CONCURRENCY_LIMITS,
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
