# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One-shot high-level deployment solver for AI Agents and production sizing.

[Role] Expose ``solve_deployment``, a single high-level call that returns:
  (1) HBM Capacity Ledger (weights, workspace, KV/seq, max VRAM concurrency);
  (2) Optimal Deployment recommendation (PD Disaggregated vs Colocated, winning
      P/D parallel tuples, P:D split, KV transfer/pool ms, B*, TTFT, TPOT,
      cluster tok/s, tok/s/die, and top runner-ups);
  (3) 4-Track Software Waterfall (eager -> shipping -> proposed ->
      target -> hardware roofline);
  (4) Top Bottleneck Operator Families & 4D Roofline (Cube MFU, Vec MFU, MBU,
      Link Util, CV Overlap) with explicit ``included_components`` provenance.
[Invariants] Strictly enforces Domain-1 fail-fast on omitted scenario/SLA/SSD
  parameters (omitted ``ttft_slo_ms`` stays explicitly unconstrained rather than
  guessing a numeric TTFT budget), Domain-2 optimal production defaults, and
  Domain-3 joint PD-vs-Colocated search.
[Timeouts & Locks] Bounded in-memory graph/SLA solves; no locks or device work.
[Side-Effect Policy] Pure in-memory evaluation; caller mappings are never mutated.
"""
from __future__ import annotations

import functools
import os
import shlex
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from ctypes import CDLL
from dataclasses import asdict, dataclass, replace
from math import inf
from pathlib import Path
from sys import float_info
from time import monotonic
from typing import Literal, Protocol, TypeAlias, TypeVar

from mindie_agent.contracts.ir.capability import (
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.types import DeploymentRole
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.dfx_progress import _current_rss_mb
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.feature_mechanisms import (
    MONOTONIC_TOLERANCE_MS,
    MS_PRECISION_DIGITS,
    WATERFALL_SCHEMA,
    _build_waterfall_payload,
    normalize_feature_track,
)
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import FirstTokenCommitBoundary, canonical_sha256
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    RepresentativeDetailRef,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.sla_ramp import (
    SolveBudgetController,
    SolveCoverageReceipt,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution
from mindie_agent.sim.prediction.runtime.accel_build import build_accel
from mindie_agent.sim.prediction.runtime.accel_loader import _check_library
from mindie_agent.sim.prediction.runtime.accel_tables import Arena
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, freeze_json
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonTree,
    normalize_json_object,
    plain_json_object,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.report import (
    US_PER_MS,
    InfeasibleDiagnosticReceipt,
    ServingPlanReceipt,
    SlaDimensionReceipt,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.scenario_contracts import (
    DeploymentMode,
    DeploymentOutcome,
    missing_scenario_error,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.stack_contracts import STACK_HOOKS
from mindie_agent.sim.schema.step import (
    CaseInput,
    Phase,
    Scope,
    StepRequest,
)
from mindie_agent.sim.spec.types import FeatureTrackKind
from mindie_agent.sim.sweep.mapreduce import (
    GRANTED_WORKERS_ENV,
    MAX_GRANTED_WORKERS,
    MIN_GRANTED_WORKERS,
    resolve_granted_workers,
    resolve_jobs,
)
from mindie_agent.sim.sweep.pd import (
    EvaluatedDeploymentCandidate,
    OptimalDeploymentReport,
    SearchCoverageSummary,
    _case_to_pd_dict,
    _prefill_prefix_split,
    _prefill_workspace_tokens,
    _reclaim_sweep_memory,
    solve_optimal_deployment_typed,
)
from mindie_agent.sim.sweep.resize import check_pos_float

compare_feature_tracks = CanonicalOriginSpine.compare_feature_tracks
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
discover_layer_cohorts = CanonicalOriginSpine.discover_layer_cohorts
_T = TypeVar("_T")


def _optional(value: _T | None) -> Slot[_T]:
    return Slot.of(value) if value is not None else EMPTY_SLOT


def _nullable(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


def _metric_value(metric: Metric[_T]) -> _T | None:
    return metric.value if metric.status == "present" else None


def _wire_fields(
    value: PoolCapacity | StepGeometry | RooflineFamily | _ReplaySla | _TrackMetrics
    | SolveCoverageReceipt | ResolvedDeploymentBinding,
) -> dict[str, JsonTree]:
    """Preserve the v1 field and tuple layout of these closed receipt types."""
    fields: dict[str, JsonTree] = asdict(value)
    return fields


def _freeze_external(report: _Record) -> FrozenJsonMapping:
    result = freeze_json(project_json(report))
    if not isinstance(result, FrozenJsonMapping):
        raise ModelingError("deployment_expected_external_report")
    return result


_NATIVE_PROBE_STEP_LIMIT = 8


@dataclass(frozen=True, slots=True)
class NativeExecutionReadiness:
    c11_available: bool
    native_step_verified: bool
    abi_snapshot_ready: bool
    reasons: tuple[str, ...]

    def to_wire(self) -> dict[str, bool | str | None]:
        return {
            "c11_available": self.c11_available, "native_step_verified": self.native_step_verified,
            "abi_snapshot_ready": self.abi_snapshot_ready,
            "backend": "c11_accel" if self.native_step_verified else "python_fallback",
            "reason": ", ".join(self.reasons) if self.reasons else None,
        }


def _probe_native_readiness() -> NativeExecutionReadiness:
    """Check the cached native engine and the registered ABI snapshots independently."""
    reasons: list[str] = []
    available = verified = abi_ready = False
    try:
        status = build_accel(check_only=True)
        match status:
            case {"ok": True, "library_ready": True, "cache_path": str(path)} if path:
                available = True
                library = CDLL(path)
                _check_library(library, status)
                arena = Arena(library)
                try:
                    arena.configure((1.0,), (1,), (0,))
                    arena.submit(((1, 0, 0, 1, 0, 0.0, 0.0, 0.0, ((0, 1.0, inf, ()),)),))
                    elapsed, _, steps, completed, _ = arena.run(0.0, inf, inf, _NATIVE_PROBE_STEP_LIMIT)
                    verified = elapsed == 1.0 and steps > 0 and completed == 1
                finally:
                    arena.close()
                if not verified:
                    reasons.append("native_step_unverified")
            case {"ok": bool(), "library_ready": False, "reason": str(reason)} if reason:
                reasons.append(reason)
            case _:
                raise ModelingError("invalid_native_accel_probe_status")
    except TimeoutError:
        raise
    except (OSError, RuntimeError, MemoryError) as error:
        reasons.append(f"native_probe_failed:{type(error).__name__}")

    try:
        registry = resolve_abi_registry()
        abi_ready = all(arch in registry.archs and registry.get_snapshot(arch).entries for arch in registered_soc_archs())
        if not abi_ready:
            reasons.append("abi_snapshots_incomplete")
    except TimeoutError:
        raise
    except (OSError, ValueError) as error:
        reasons.append(f"abi_snapshot_probe_failed:{type(error).__name__}")
    return NativeExecutionReadiness(available, verified, abi_ready, tuple(reasons))


def _native_execution_readiness() -> dict[str, bool | str | None]:
    """Wire projection for callers of the standalone readiness probe."""
    return _probe_native_readiness().to_wire()


SOLVE_SCHEMA = "mindie-sim.deployment-solution/1"
VALID_SOLVE_MODES = frozenset({"simulation", "modeling"})
BYTES_PER_GIB = float(1024 ** 3)
TOP_RUNNER_UPS = 3
TOP_BOTTLENECK_FAMILIES = 8
GIB_DIGITS = 3
RATIO_DIGITS = 4
PCT_SCALE = 100.0
MS_PER_SECOND = NS_PER_US = 1000
NS_PER_MS = NS_PER_US * MS_PER_SECOND
DEFAULT_AUTO_SOLVE_WORKERS = 16
_PYTEST_GUARD_ENV_KEYS = ("PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER")


def _resolve_solve_workers(
    jobs: JsonTree,
    granted_workers: int | None,
) -> int:
    """Resolve deterministic bounded worker concurrency for ``solve_deployment``."""
    parsed_jobs: int | str | None
    if jobs is None:
        parsed_jobs = None
    elif isinstance(jobs, bool):
        raise ModelingError(f"invalid_jobs:{jobs!r}")
    elif isinstance(jobs, int):
        if jobs < MIN_GRANTED_WORKERS:
            raise ModelingError(f"invalid_jobs:{jobs!r}")
        parsed_jobs = min(MAX_GRANTED_WORKERS, int(jobs))
    elif isinstance(jobs, str):
        norm = jobs.strip().lower()
        if norm == "auto":
            parsed_jobs = "auto"
        else:
            try:
                val = int(norm)
            except ValueError as exc:
                raise ModelingError(f"invalid_jobs:{jobs!r}") from exc
            if val < MIN_GRANTED_WORKERS:
                raise ModelingError(f"invalid_jobs:{jobs!r}")
            parsed_jobs = min(MAX_GRANTED_WORKERS, val)
    else:
        raise ModelingError(f"invalid_jobs:{jobs!r}")

    gw = resolve_granted_workers(granted_workers) if granted_workers is not None else None
    if isinstance(parsed_jobs, int) and gw is not None:
        if parsed_jobs != gw:
            raise ModelingError(f"conflicting_jobs_and_granted_workers:{parsed_jobs}!={gw}")
        return parsed_jobs
    if isinstance(parsed_jobs, int):
        return parsed_jobs
    if gw is not None:
        return gw
    if parsed_jobs is None and any(os.environ.get(key) for key in _PYTEST_GUARD_ENV_KEYS):
        return MIN_GRANTED_WORKERS
    raw_env = os.environ.get(GRANTED_WORKERS_ENV)
    if raw_env is not None and str(raw_env).strip():
        return resolve_granted_workers(None)
    auto_workers = resolve_jobs("auto", task_count=DEFAULT_AUTO_SOLVE_WORKERS)
    return max(MIN_GRANTED_WORKERS, min(MAX_GRANTED_WORKERS, int(auto_workers)))


SolveMode = Literal["modeling", "simulation"]
_ReplayVeto = Literal["hbm_oom", "target_replay_ttft_sla", "target_replay_tpot_sla"]


def _resolve_solve_mode(mode: str | None) -> SolveMode:
    norm = str(mode or "modeling").strip().lower()
    match norm:
        case "modeling" | "simulation" as resolved:
            return resolved
        case _:
            raise ModelingError(f"invalid_solve_mode:{mode}")


def _resolve_kv_pooling_mode(kv_pooling: str | bool | None) -> str | None:
    """Translate high-level ``kv_pooling`` selector into a PD transfer mode."""
    if kv_pooling is None:
        return None
    if isinstance(kv_pooling, bool):
        return "pooled_dram_ssd" if kv_pooling else "direct_blocking_d2d"
    norm = str(kv_pooling).strip().lower()
    if norm in {"", "auto"}:
        return None
    if norm in {"off", "none", "false", "disabled", "no"}:
        return "direct_blocking_d2d"
    if norm in {"on", "true", "pooled", "pooled_dram_ssd", "dram", "ssd"}:
        return "pooled_dram_ssd"
    if norm in {"direct_blocking_d2d", "layerwise_overlap_d2d"}:
        return norm
    raise ModelingError(f"invalid_kv_pooling_mode:{kv_pooling}")


_BYTES_PER_MIB = 1024 ** 2
_DEFAULT_SOLVE_RSS_GROWTH_BYTES = 512 * _BYTES_PER_MIB
_DEFAULT_SOLVE_REPLAY_LIMIT = 1024


class _SolveBudget:
    """Mutable counters implementing the SolveBudgetController protocol."""

    __slots__ = ("start", "deadline", "rss_limit_bytes", "realized_evals", "peak_rss_bytes")

    def __init__(self, start: float, deadline: Deadline | None, rss_limit_bytes: int, *, peak_rss_bytes: int) -> None:
        self.start = start
        self.deadline = deadline
        self.rss_limit_bytes = rss_limit_bytes
        self.realized_evals = 0
        self.peak_rss_bytes = peak_rss_bytes

    def can_spend_eval(self) -> bool:
        self.peak_rss_bytes = max(self.peak_rss_bytes, int(_current_rss_mb() * _BYTES_PER_MIB))
        return (
            (self.deadline is None or not self.deadline.is_expired())
            and self.peak_rss_bytes < self.rss_limit_bytes
            and self.realized_evals < _DEFAULT_SOLVE_REPLAY_LIMIT
        )

    def record_eval(self, *, elapsed_ms: float, aggregate_rss_bytes: int) -> None:
        self.realized_evals += 1
        self.peak_rss_bytes = max(self.peak_rss_bytes, aggregate_rss_bytes)

    def finalize(
        self, *, covered_frontier_count: int, unresolved_candidates: int,
        unresolved_ranges: tuple[tuple[int, int], ...] = (), candidates_pruned_static: int = 0,
        beam_pruned_frontier: int = 0, proof_excluded_domains: tuple[str, ...] = (),
    ) -> SolveCoverageReceipt:
        now = monotonic()
        status: Literal["complete", "deadline_exceeded", "rss_capped", "budget_exhausted"]
        if not (unresolved_candidates or unresolved_ranges):
            status = "complete"
        elif self.deadline is not None and self.deadline.is_expired(now=now):
            status = "deadline_exceeded"
        elif self.peak_rss_bytes >= self.rss_limit_bytes:
            status = "rss_capped"
        else:
            status = "budget_exhausted"
        return SolveCoverageReceipt(
            status, self.realized_evals, _DEFAULT_SOLVE_REPLAY_LIMIT,
            (now - self.start) * MS_PER_SECOND,
            self.deadline.remaining_s(now=self.start) * MS_PER_SECOND if self.deadline is not None else 0.0,
            self.peak_rss_bytes, self.rss_limit_bytes, covered_frontier_count,
            unresolved_candidates, unresolved_ranges, candidates_pruned_static,
            beam_pruned_frontier, proof_excluded_domains,
        )


_Record: TypeAlias = Mapping[str, JsonTree]
_Spec: TypeAlias = str | _Record
_ExportValue: TypeAlias = JsonTree | StepRequest | tuple[EvaluatedOriginReceipt, PhysicalKernelPlan]
_ExportSource: TypeAlias = Mapping[str, _ExportValue]
_EfficiencyProjector: TypeAlias = Callable[[EvaluatedOriginReceipt, StepRequest], _Record]


@dataclass(frozen=True, slots=True, kw_only=True)
class _SweepOptions:
    admission_mode: SimulationAdmissionMode
    num_devices: int
    prompt_tokens: int
    output_tokens: int
    ttft_sla_ms: float | None
    tpot_sla_ms: float | None
    deployment_mode: DeploymentMode
    pd_transfer_mode: str | None
    kv_transfer_bw_gbps: float | None
    kv_transfer_bytes_per_s: float | None
    max_concurrency: int | None
    arrival_rps: float | None
    first_token_boundary: FirstTokenCommitBoundary
    itl_sla_ms: float | None
    pool_dram_ratio: float | None
    pool_ssd_ratio: float
    pool_prefix_hit_ratio: float
    ddr_bw_gbps: float | None
    ssd_bw_gbps: float | None
    pinned_parallel: Mapping[str, int] | None
    pinned_prefill_parallel: Mapping[str, int] | None
    pinned_decode_parallel: Mapping[str, int] | None
    mtp_proposal_tokens: int | None
    mtp_acceptance_length: float | None
    max_sequences_per_dp: int | None
    quant: _Spec | None
    layers: int | None
    ranks_per_node: int | None
    topology_preset: str | None
    runtime_stack: _Spec | None
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    allow_unconstrained_ttft: bool
    granted_workers: int


@dataclass(frozen=True, slots=True)
class _RoleCase:
    role: DeploymentRole
    case: Case
    purpose: Literal["representative", "companion", "capacity_probe"]


@dataclass(frozen=True, slots=True)
class _EvaluatedRole:
    source: _RoleCase
    request: StepRequest
    origin: EvaluatedOriginReceipt
    binding: Slot[ResolvedDeploymentBinding]
    plan: Slot[PhysicalKernelPlan] = EMPTY_SLOT
    modeling: Slot[ModelingReport] = EMPTY_SLOT
    emitted_tokens: Slot[float] = EMPTY_SLOT

    @property
    def role(self) -> DeploymentRole:
        return self.source.role

    @property
    def case(self) -> Case:
        return self.source.case

    @property
    def target_evaluated(self) -> bool:
        return self.modeling.present

    @property
    def memory_role(self) -> str:
        return self.role.removeprefix("pd_")


def _winner_role_cases(solved: OptimalDeploymentReport) -> tuple[_RoleCase, ...]:
    mode = solved.winner_mode.value
    outcome = solved.deployment_outcome
    if mode != "pd_disaggregated":
        return (_RoleCase(mode, outcome.winner_case.value, "representative"),)
    prefill, decode = outcome.prefill_case.value, outcome.decode_case.value
    if solved.output_tokens == 1:
        # The prefill commit completes the request. Preserve both pool bindings
        # and capacity receipts without reporting a synthetic decode as service.
        return (
            _RoleCase("pd_prefill", prefill, "representative"),
            _RoleCase("pd_decode", decode, "capacity_probe"),
        )
    return _RoleCase("pd_prefill", prefill, "companion"), _RoleCase("pd_decode", decode, "representative")


def _representative(roles: Sequence[_EvaluatedRole]) -> _EvaluatedRole:
    (winner,) = (item for item in roles if item.source.purpose == "representative")
    return winner


def _evaluated_role(
    source: _RoleCase, solved: OptimalDeploymentReport, *, prompt: int, output: int,
    primitive_table: PrimitiveTable | None,
    admission_mode: SimulationAdmissionMode, retain_plan: bool = False, apply_target_envelope: bool = False,
) -> _EvaluatedRole:
    role = source.role
    spine = CanonicalOriginSpine(source.case, primitive_table=_optional(primitive_table))
    best = solved.best_configuration.value
    phase: Phase
    emitted: Slot[float] = EMPTY_SLOT
    if role == "pd_prefill" or (role == "colocated" and output == 1):
        phase = "prefill"
        if best.prefill_work.present:
            prefill = best.prefill_work.value
            query, context = prefill.compute_tokens, prefill.hit_tokens
        else:
            query, context = _prefill_prefix_split(spine.case, prompt)
        tokens = _prefill_workspace_tokens(spine.case, query)
        context += query - tokens
        sequences = 1
    else:
        phase, context = "decode", prompt
        tokens, accepted = _resolve_speculative_tokens(
            spine.case, output_budget=output, tokens_per_seq=None, emitted_tokens_per_seq=None,
        )
        emitted = _optional(accepted)
        # Check resident capacity for a single decode request on an idle pool.
        # The observed decode peak remains zero on the candidate and its receipt.
        sequences = 1 if source.purpose == "capacity_probe" else best.b_feasible
        if sequences < 1:
            raise ModelingError("winner_decode_batch_required")
    request = StepRequest(phase=phase, scope="model", tokens=tokens, context=context, sequences=sequences,
                          admission_mode=admission_mode)
    env = spine.resolve_environment(request)
    binding = Slot(tuple(item for item in best.bindings if item.role == role))
    if best.bindings and not binding.present:
        raise ModelingError(f"winner_missing_deployment_binding:{role}")
    if binding.present and env.hardware.runtime_env.present:
        process = Slot(tuple(value for key, value in binding.value.hccl_expansion_by_comm if key == "process"))
        if process.present and process.value != env.hardware.runtime_env.value.hccl_op_expansion_mode:
            raise ModelingError(f"winner_hccl_expansion_mismatch:{role}")
    invocation = spine.resolve_invocation(request, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    if binding.present:
        plan = replace(plan, resolved_deployment_sha256=binding.value.binding_sha256)
    modeling: Slot[ModelingReport] = EMPTY_SLOT
    if apply_target_envelope:
        origin, execution = record_plan_execution(plan, request.scope)
        modeling = Slot.of(build_modeling_report(execution))
    else:
        origin = spine.evaluate(plan, request.scope)
    return _EvaluatedRole(source, request, origin, binding, Slot.of(plan) if retain_plan else EMPTY_SLOT, modeling, emitted)


@dataclass(frozen=True, slots=True)
class PoolCapacity:
    role: DeploymentRole
    hbm_capacity_gib: float
    weights_gib: float
    workspace_gib: float
    kv_per_seq_gib: float
    free_hbm_headroom_gib: float
    max_seqs_per_dp_vram: int
    configured_max_num_seqs: int
    feasible: bool

    @classmethod
    def measure(cls, row: _EvaluatedRole, best: EvaluatedDeploymentCandidate) -> PoolCapacity:
        memory = row.origin.memory
        sequences = row.request.sequences
        batch = sequences if isinstance(sequences, int) else sum(sequences)
        return cls(
            row.role, round(memory.installed_hbm_bytes / BYTES_PER_GIB, GIB_DIGITS),
            round(memory.weights_bytes / BYTES_PER_GIB, GIB_DIGITS),
            round(memory.workspace_bytes / BYTES_PER_GIB, GIB_DIGITS),
            memory.kv_cache_bytes / batch / BYTES_PER_GIB, round(memory.headroom_bytes / BYTES_PER_GIB, GIB_DIGITS),
            best.b_vram_max, best.configured_max_num_seqs, memory.fits_hbm,
        )

    def to_wire(self) -> dict[str, JsonTree]:
        return _wire_fields(self)


@dataclass(frozen=True, slots=True)
class CapacityLedger:
    pools: tuple[PoolCapacity, ...]

    @property
    def representative(self) -> Slot[PoolCapacity]:
        return Slot.of(self.pools[-1]) if self.pools else EMPTY_SLOT

    @property
    def feasible(self) -> bool:
        return bool(self.pools) and all(pool.feasible for pool in self.pools)

    def to_wire(self) -> dict[str, JsonTree]:
        if not self.pools:
            return {"role": "none", "feasible": False}
        if len(self.pools) == 1:
            return self.pools[0].to_wire()
        prefill, decode = self.pools
        return {
            **decode.to_wire(), "prefill": prefill.to_wire(), "decode": decode.to_wire(), "feasible": self.feasible,
        }


def _shipping_challengers(
    solved: OptimalDeploymentReport, winner: EvaluatedDeploymentCandidate,
) -> tuple[EvaluatedDeploymentCandidate, ...]:
    seen = {winner.plan_identity}
    runners: list[EvaluatedDeploymentCandidate] = []
    for row in solved.candidates:
        if not row.feasible or (identity := row.plan_identity) in seen:
            continue
        seen.add(identity)
        runners.append(row)
        if len(runners) == TOP_RUNNER_UPS:
            break
    return tuple(runners)


def _serving_plan(
    evaluated: Sequence[_EvaluatedRole], best: EvaluatedDeploymentCandidate,
    coverage: SolveCoverageReceipt, repro_cmd: str, allocated_dies: int,
) -> tuple[ServingPlanReceipt, tuple[ResolvedDeploymentBinding, ...]]:
    winner = _representative(evaluated)
    origin = winner.origin
    summary = origin.summary
    bindings = tuple(row.binding.value for row in evaluated if row.binding.present)
    deployment_hashes = tuple(row.origin.resolved_deployment_sha256 for row in evaluated)
    workload_hashes = tuple(row.origin.workload_binding_sha256 for row in evaluated)
    kernel = next(iter(origin.kernels), None)
    detail = RepresentativeDetailRef(
        origin.receipt_sha256, winner.role, 0, kernel.occurrence_key[2] if kernel else 0,
        canonical_sha256(kernel.occurrence_key) if kernel else "",
    )
    sla_dimensions = best.sla_dimensions
    certified_batch = best.certified_batch
    if not isinstance(winner.request.sequences, int):
        raise ModelingError("deployment_requires_uniform_sequences")
    window = best.serving_window_ms
    kpis = StepKpiReceipt(
        step_span_ns=summary.step_span_ns, idle_or_wait_ns=summary.idle_or_wait_ns,
        step_l_star_ns=round(summary.l_star_step_us * NS_PER_US),
        step_conservation_err_ns=summary.step_conservation_err_ns, waterfall_residual_ns=Metric.unobserved(),
        allocated_dies=allocated_dies, used_dies=best.used_dies,
        exposed_cube_ns=round(summary.exposed_cube_us * NS_PER_US),
        exposed_vector_ns=round(summary.exposed_vector_us * NS_PER_US),
        exposed_hbm_ns=round(summary.exposed_hbm_us * NS_PER_US),
        exposed_comm_ns=round(summary.exposed_comm_us * NS_PER_US),
        exposed_aicpu_ns=round(summary.exposed_aicpu_us * NS_PER_US),
        exposed_host_bubble_ns=round(summary.exposed_host_bubble_us * NS_PER_US),
        goodput_cluster_tps=best.goodput_cluster_tps,
        input_tps=best.input_tps,
        serving_output_tps_per_die=best.serving_output_tps_per_die,
        serving_window_ns=Metric.present(round(window.value * NS_PER_MS)) if window.status == "present" else Metric.unobserved(),
        sla_dimensions=sla_dimensions,
        sla_verdict="PASS" if any(item.status == "PASS" for item in sla_dimensions) else "UNCONSTRAINED",
        goodput_tps_per_allocated_die=best.goodput_tps_per_allocated_die,
        passing_output_tps_per_allocated_die=Metric.unobserved(),
        tpot_mean_ctx_ms=Metric.unobserved(),
        tpot_tail_ctx_ms=Metric.unobserved(),
        ttft_service_ms=best.ttft_ms,
        b_active_per_dp=Metric.present(winner.request.sequences),
        b_sla_max=certified_batch, b_sla_certified_global=certified_batch.status == "present",
        b_goodput_opt=best.b_goodput_opt, b_vram_max=Metric.present(best.b_vram_max),
        cube_mfu_pct=Metric.present(summary.mfu * PCT_SCALE),
        vec_mfu_pct=Metric.present(summary.vec_mfu * PCT_SCALE),
        hbm_mbu_pct=Metric.present(summary.mbu * PCT_SCALE),
        link_util_pct=Metric.present(summary.link_util * PCT_SCALE),
    )
    return ServingPlanReceipt(
        origin.receipt_sha256, "",  # Runners are search candidates without an evaluated origin.
        deployment_hashes[0] if len(deployment_hashes) == 1 else canonical_sha256(deployment_hashes),
        workload_hashes[0] if len(workload_hashes) == 1 else canonical_sha256(workload_hashes),
        detail, kpis, repro_cmd, coverage_receipt=Slot.of(coverage),
    ), bindings


class SolveArtifactWriter(Protocol):
    def __call__(
        self,
        *,
        model: str | Mapping[str, JsonTree],
        hardware: str | Mapping[str, JsonTree],
        runtime_stack: _Spec,
        wf_kw: Mapping[str, JsonTree],
        before_solved: _ExportSource,
        after_solved: _ExportSource | None,
        prompt_tokens: int,
        output_tokens: int,
        scope: str,
        xlsx_path: str | Path | None,
        trace_path: str | Path | None,
        compare_track: str,
        target_track: str,
        mode: str,
    ) -> dict[str, JsonTree]: ...


_DEFAULT_ARTIFACT_WRITER: SolveArtifactWriter | None = None


def _register_artifact_writer(writer: SolveArtifactWriter) -> None:
    """Register the default upper-layer artifact exporter for ``solve_deployment``."""
    global _DEFAULT_ARTIFACT_WRITER
    _DEFAULT_ARTIFACT_WRITER = writer


@dataclass(frozen=True, slots=True)
class _TrackMetrics:
    operator_sum_ms: float
    total_hbm_bytes: float
    network_mbu: float
    network_cube_mfu: float
    network_vec_mfu: float
    network_link_util: float
    network_roofline_efficiency: float


@dataclass(frozen=True, slots=True)
class _FeatureTrack:
    name: FeatureTrackKind
    step_ns: int
    stack: str
    active_mechanisms: tuple[str, ...]
    metrics: _TrackMetrics


@dataclass(frozen=True, slots=True)
class _Waterfall:
    model: str
    hardware_sku: str
    runtime_stack: str
    geometry: StepGeometry
    tracks: tuple[_FeatureTrack, ...]
    roof_ms: float
    structural_cohorts: int
    full_model_layers: int

    def to_wire(self) -> dict[str, JsonTree]:
        eager, ship, proposed, target = (track.step_ns for track in self.tracks)
        roof_ns, tol = round(self.roof_ms * NS_PER_MS), round(MONOTONIC_TOLERANCE_MS * NS_PER_MS)
        eager_monotonic = eager + tol >= ship
        wf = _build_waterfall_payload(
            analyses={track.name: _wire_fields(track.metrics) for track in self.tracks},
            reports={track.name: {
                "stack": track.stack, "active_mechanisms": [{"id": item} for item in track.active_mechanisms],
            } for track in self.tracks},
            step_ns={track.name: track.step_ns for track in self.tracks},
            roof_ns=roof_ns, roof_1p0_ms=self.roof_ms, pr_ablations=[], loo_ablations=[],
        )
        return {
            "schema": WATERFALL_SCHEMA, "model": self.model, "hardware_sku": self.hardware_sku,
            "runtime_stack": self.runtime_stack, "repository": "", "geometry": self.geometry.to_wire(),
            "monotonic_verified": eager_monotonic and ship + tol >= proposed and proposed + tol >= target and target + tol >= roof_ns,
            "eager_vs_shipping_monotonic": eager_monotonic,
            "waterfall": plain_json_object(normalize_json_object(wf)),
            "efficiency_reference": {
                "physical_ideal_ms": round(self.roof_ms, MS_PRECISION_DIGITS),
                "basis": "physical_1p0x_critical_path_roofline",
            },
            "structural_cohorts": self.structural_cohorts, "full_model_layers": self.full_model_layers,
        }


def _compare_feature_tracks_clean(winner: _EvaluatedRole, runtime_stack: _Spec | None) -> _Waterfall:
    """Compare the four feature tracks with a clean scenario per track."""
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.resolve import resolve_step
    from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
    from mindie_agent.sim.resolve.scenario import resolve_bound_scenario

    winner_case = winner.case
    request = winner.request
    if not isinstance(request.sequences, int):
        raise ModelingError("solve_feature_ablation_requires_uniform_sequences")
    base_step = case_request_to_resolved_step(winner_case, request)
    base_spec = base_step.scenario.spec
    reports: list[_FeatureTrack] = []
    roof_ms = 0.0
    tracks: tuple[FeatureTrackKind, ...] = ("eager", "shipping", "proposed", "target")
    for track in tracks:
        t_opt = replace(
            base_spec.opt,
            feature_track=track,
            graph_capture="eager" if track == "eager" else base_spec.opt.graph_capture,
            torch_compile=(track != "eager"),
        )
        t_spec = replace(base_spec, opt=t_opt)
        scen = resolve_bound_scenario(t_spec, winner_case.model)
        comp = admit_and_compile_step(resolve_step(
            scen, base_step.request, state_version=request.state_version, placement=request.requests_by_replica,
        ), evaluate=True)
        receipt = comp.evaluated_origin.value
        s = receipt.summary
        reports.append(_FeatureTrack(
            track, s.step_span_ns, scen.stack_profile.stack_id,
            tuple(sorted(comp.environment.feature_plan.enabled_feature_ids)),
            _TrackMetrics(
                sum(k.duration_us / US_PER_MS for k in receipt.kernels),
                float(sum(k.hbm_total_bytes for k in receipt.kernels)),
                s.mbu, s.mfu, s.vec_mfu, s.link_util, s.overlap_efficiency,
            ),
        ))
        if track == "target":
            lower_bound_us = max(s.l_star_critical_path_us, s.l_star_resource_cut_us)
            roof_ms = (lower_bound_us if lower_bound_us > 0 else s.l_star_step_us) / US_PER_MS
    stack_label = runtime_stack if isinstance(runtime_stack, str) else STACK_HOOKS.get().default_stack_id
    return _Waterfall(
        winner_case.model.name, winner_case.machine.sku or winner_case.machine.name, stack_label,
        StepGeometry.from_request(request), tuple(reports), roof_ms,
        len(discover_layer_cohorts(winner_case).cohorts), int(winner_case.model.layers),
    )


def _export_source(
    sweep: OptimalDeploymentReport, winner: _EvaluatedRole, plan: ServingPlanReceipt | None = None,
) -> _ExportSource:
    """The existing artifact writer owns the wire bundle boundary."""
    raw: dict[str, JsonTree] = sweep.to_wire()
    result: dict[str, _ExportValue] = {
        **raw, "step_request": winner.request, "export_case": _case_to_pd_dict(winner.case),
        "export_bundle": (winner.origin, winner.plan.value),
    }
    if plan is not None:
        serving: dict[str, JsonTree] = {**plain_json_object(wire_mapping(project_json(plan), "serving_plan"))}
        if winner.role == "colocated" and sweep.output_tokens == 1:
            # The workbook describes a physical step, without deployment search results.
            kpi = plan.kpi_receipt
            serving["kpi_receipt"] = {
                "step_span_ns": kpi.step_span_ns, "idle_or_wait_ns": kpi.idle_or_wait_ns,
                "step_conservation_err_ns": kpi.step_conservation_err_ns, "allocated_dies": kpi.allocated_dies,
                "used_dies": kpi.used_dies, "exposed_cube_ns": kpi.exposed_cube_ns,
                "exposed_vector_ns": kpi.exposed_vector_ns, "exposed_hbm_ns": kpi.exposed_hbm_ns,
                "exposed_comm_ns": kpi.exposed_comm_ns, "exposed_aicpu_ns": kpi.exposed_aicpu_ns,
                "exposed_host_bubble_ns": kpi.exposed_host_bubble_ns,
                "goodput_cluster_tps": _metric_value(kpi.goodput_cluster_tps),
                "goodput_tps_per_allocated_die": _metric_value(kpi.goodput_tps_per_allocated_die),
                "input_tps": _metric_value(kpi.input_tps),
                "serving_output_tps_per_die": _metric_value(kpi.serving_output_tps_per_die),
                "serving_window_ns": _metric_value(kpi.serving_window_ns),
            }
        result["serving_plan"] = serving
    return result


def _publish_winner(
    *, sweep: OptimalDeploymentReport, before: OptimalDeploymentReport | None, winner: _EvaluatedRole,
    plan: ServingPlanReceipt, model: _Spec, hardware: _Spec, options: _SweepOptions,
    budget: SolveBudgetController, primitive_table: PrimitiveTable | None, artifact_writer: SolveArtifactWriter,
    xlsx_path: str | Path | None, trace_path: str | Path | None, compare_track: str, track: str, mode: SolveMode,
) -> FrozenJsonMapping:
    before_export = _export_source(sweep, winner, plan)
    after_export: _ExportSource | None = None
    if xlsx_path is not None and before is not None and before.feasible and budget.can_spend_eval():
        (source,) = (item for item in _winner_role_cases(before) if item.purpose == "representative")
        baseline = _evaluated_role(
            source, before, prompt=options.prompt_tokens, output=options.output_tokens,
            primitive_table=primitive_table, retain_plan=True, admission_mode=options.admission_mode,
        )
        after_export, before_export = before_export, _export_source(before, baseline)
    runtime = winner.case.runtime
    par = runtime.parallel
    proposals = sweep.best_configuration.value.mtp_proposal_tokens
    export_kw: dict[str, JsonTree] = dict(
        tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=par.cp,
        parallel="fixed", layers=options.layers, quant=options.quant,
        kv_cache_dtype=options.kv_cache_dtype, indexer_kv_dtype=options.indexer_kv_dtype,
        topology_preset=options.topology_preset, ranks_per_node=options.ranks_per_node,
        prompt_tokens=options.prompt_tokens, output_tokens=options.output_tokens,
        ttft_slo_ms=None if winner.role == "pd_decode" else options.ttft_sla_ms,
        tpot_slo_ms=None if winner.role == "pd_prefill" else options.tpot_sla_ms,
        max_num_seqs=runtime.max_num_seqs, max_num_batched_tokens=runtime.max_num_batched_tokens,
        mtp_proposal_tokens=proposals, role=winner.role, homogeneous_graph_reuse="auto",
    )
    if proposals > 0:
        acceptance = options.mtp_acceptance_length
        if acceptance is None:
            acceptance = _nullable(runtime.mtp_acceptance_length)
        if acceptance is None:
            raise ModelingError(f"speculative_acceptance_length_required:{winner.role}:K={proposals}")
        export_kw["mtp_acceptance_length"] = float(acceptance)
    exports = artifact_writer(
        model=model, hardware=hardware,
        runtime_stack=options.runtime_stack if options.runtime_stack is not None else STACK_HOOKS.get().default_stack_id,
        wf_kw=plain_json_object(normalize_json_object(export_kw)), before_solved=before_export, after_solved=after_export,
        prompt_tokens=options.prompt_tokens, output_tokens=options.output_tokens, scope=winner.request.scope,
        xlsx_path=xlsx_path, trace_path=trace_path, compare_track=compare_track, target_track=track, mode=mode,
    )
    return _freeze_external({**exports, "replay_basis": "canonical_hub_winner"} if winner.target_evaluated else exports)


@dataclass(frozen=True, slots=True)
class _ReplaySla:
    metric: Literal["ttft_ms", "tpot_ms"]
    target: float
    observed: float
    status: Literal["PASS", "FAIL", "UNRESOLVED"]


def _target_replay_sla(
    winner: _EvaluatedRole | None, best: EvaluatedDeploymentCandidate | None, shared_kw: _SweepOptions,
) -> _ReplaySla | None:
    if winner is None or not winner.target_evaluated:
        return None
    assert best is not None
    measured = winner.origin.summary.step_span_ns / NS_PER_MS
    metric: Literal["ttft_ms", "tpot_ms"]
    if winner.request.phase == "prefill":
        metric, limit = "ttft_ms", shared_kw.ttft_sla_ms
        compute = (best.prefill_work.value.compute_tokens if best.prefill_work.present
                   else _prefill_prefix_split(winner.case, shared_kw.prompt_tokens)[0])
        complete = winner.request.tokens == compute
    else:
        metric, limit = "tpot_ms", shared_kw.tpot_sla_ms
        if limit is None:
            return None
        if not winner.emitted_tokens.present or winner.emitted_tokens.value <= 0.0:
            raise ModelingError("target_decode_acceptance_required")
        measured /= winner.emitted_tokens.value
        complete = False
    if limit is None:
        return None
    # One replay can refute the limit. Full chunked TTFT and the decode ramp
    # require more than a single representative observation for a pass.
    return _ReplaySla(metric, limit, measured, "FAIL" if measured > limit else "PASS" if complete else "UNRESOLVED")


@dataclass(frozen=True, slots=True)
class _TrackReplay:
    origin_receipt_sha256: str
    plan_sha256: str
    phase: Phase
    step_ms: float
    sla_dimension: Slot[_ReplaySla]
    modeling: Slot[ModelingReport]

    def to_wire(self) -> dict[str, JsonTree]:
        evidence: dict[str, JsonTree] = {
            "replay": {
                "origin_receipt_sha256": self.origin_receipt_sha256, "plan_sha256": self.plan_sha256,
                "phase": self.phase, "step_ms": self.step_ms,
                "sla_dimension": _wire_fields(self.sla_dimension.value) if self.sla_dimension.present else None,
            },
        }
        if self.modeling.present:
            report = self.modeling.value
            evidence["modeling"] = {
                "physical_plan_sha256": report.physical_plan_sha256, "origin_receipt_sha256": report.origin_receipt_sha256,
                "primitive_table_sha256": report.primitive_table_sha256, "scope": report.bounds.scope,
                "t_sim_ns": report.t_sim_ns, "l_hw_global_ns": report.bounds.l_hw_global_ns,
                "l_arch_practical_ns": report.bounds.l_arch_practical_ns,
            }
        return evidence


@dataclass(frozen=True, slots=True)
class _IsoSlaState:
    track: str
    status: Literal["partial", "budget_incomplete", "feasible", "infeasible"]
    reason: str
    best: Slot[EvaluatedDeploymentCandidate] = EMPTY_SLOT
    ttft_ms: Metric[float] = Metric.unobserved()
    tpot_ms: Metric[float] = Metric.unobserved()
    sla_dimensions: tuple[SlaDimensionReceipt, ...] = ()
    replay: Slot[_TrackReplay] = EMPTY_SLOT
    composed_decode_ramp: bool = False

    def to_wire(self) -> dict[str, JsonTree]:
        state: dict[str, JsonTree] = {"track": self.track, "status": self.status, "reason": self.reason}
        if self.status != "partial":
            best = self.best
            state.update(
                winner_mode=best.value.deployment_mode if best.present else None,
                parallel=best.value.parallel.to_dict() if best.present else None,
                b_feasible=best.value.b_feasible if best.present else None, ttft_ms=_metric_value(self.ttft_ms),
                effective_tpot_ms=_metric_value(self.tpot_ms), sla_dimensions=project_json(self.sla_dimensions),
                sustainable_tps_per_die=_metric_value(best.value.sustainable_tps_per_die) if best.present else None,
            )
        if self.replay.present:
            state.update(self.replay.value.to_wire())
        if self.composed_decode_ramp:
            state["decode_sizing_basis"] = "composed_track_sla_ramp"
        return state


def _iso_sla_state(
    solved: OptimalDeploymentReport | None, track: str, winner: _EvaluatedRole | None = None,
    replay_sla: _ReplaySla | None = None, *, composed_decode_ramp: bool = False,
) -> _IsoSlaState:
    if solved is None:
        return _IsoSlaState(track, "partial", "SIM_BUDGET_EXHAUSTED", composed_decode_ramp=composed_decode_ramp)
    outcome = solved.deployment_outcome
    replay = None if winner is None else _TrackReplay(
        winner.origin.receipt_sha256, winner.origin.physical_plan_sha256, winner.request.phase,
        winner.origin.summary.step_span_ns / NS_PER_MS, _optional(replay_sla), winner.modeling,
    )
    return _IsoSlaState(
        track, "budget_incomplete" if solved.search_coverage.unresolved_candidates
        else "feasible" if solved.feasible else "infeasible",
        outcome.limiting_constraint, solved.best_configuration, outcome.verified_ttft_ms, outcome.verified_tpot_ms,
        solved.sla_dimensions, _optional(replay), composed_decode_ramp,
    )


@dataclass(frozen=True, slots=True)
class _IsoComparison:
    status: Literal["single_plan", "unavailable", "compared", "partial", "infeasible"]
    reason: Slot[str]
    track: str
    mode: SolveMode
    allow_unbound_formula: bool
    before: Slot[_IsoSlaState] = EMPTY_SLOT
    after: Slot[_IsoSlaState] = EMPTY_SLOT

    def to_wire(self) -> dict[str, JsonTree]:
        result: dict[str, JsonTree] = {"status": self.status, "reason": _nullable(self.reason), "track": self.track}
        if self.before.present:
            result.update(
                mode=self.mode, allow_unbound_formula=self.allow_unbound_formula,
                before=self.before.value.to_wire(), after=self.after.value.to_wire(),
            )
        return result


@dataclass(frozen=True, slots=True)
class DeploymentScenario:
    prompt_tokens: int
    output_tokens: int
    ttft_slo_ms: Slot[float]
    tpot_slo_ms: Slot[float]
    deployment_mode: DeploymentMode
    kv_pooling: Slot[str | bool]
    max_concurrency: Slot[int]
    max_sequences_per_dp: Slot[int]
    arrival_rps: Slot[float]

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "ttft_slo_ms": _nullable(self.ttft_slo_ms), "tpot_slo_ms": _nullable(self.tpot_slo_ms),
            "deployment_mode": self.deployment_mode, "kv_pooling": _nullable(self.kv_pooling),
            "max_concurrency": _nullable(self.max_concurrency),
            "max_sequences_per_dp": _nullable(self.max_sequences_per_dp), "arrival_rps": _nullable(self.arrival_rps),
        }


@dataclass(frozen=True, slots=True)
class DeploymentRecommendation:
    deployment_mode: DeploymentMode
    sweep: Slot[OptimalDeploymentReport]
    outcome: Slot[DeploymentOutcome]
    runner_ups: tuple[EvaluatedDeploymentCandidate, ...]

    @classmethod
    def after_replay(
        cls, mode: DeploymentMode, solved: OptimalDeploymentReport | None, *, veto: Slot[_ReplayVeto], partial: bool,
    ) -> DeploymentRecommendation:
        """Retain the unmodified incumbent as search evidence, never as a vetoed recommendation."""
        if solved is None:
            if not partial or veto.present:
                raise ModelingError("missing_deployment_search")
            return cls(mode, EMPTY_SLOT, EMPTY_SLOT, ())
        decision = solved.deployment_outcome
        if veto.present:
            if not solved.feasible:
                raise ModelingError("replay_veto_without_search_winner")
            decision = replace(
                decision, status="budget_incomplete" if partial else "infeasible",
                limiting_constraint=veto.value, feasible_b_per_dp=0,
                winner_case=EMPTY_SLOT, prefill_case=EMPTY_SLOT, decode_case=EMPTY_SLOT,
            )
        elif partial and not solved.feasible:
            decision = replace(decision, status="budget_incomplete")
        alternatives = (
            _shipping_challengers(solved, solved.best_configuration.value) if decision.status == "feasible" else ()
        )
        return cls(mode, Slot.of(solved), Slot.of(decision), alternatives)

    @property
    def feasible(self) -> bool:
        return self.outcome.present and self.outcome.value.status == "feasible"

    @property
    def limiting_constraint(self) -> str:
        return self.outcome.value.limiting_constraint if self.outcome.present else "SIM_BUDGET_EXHAUSTED"

    @property
    def best_configuration(self) -> Slot[EvaluatedDeploymentCandidate]:
        return self.sweep.value.best_configuration if self.feasible else EMPTY_SLOT

    @property
    def winner_mode(self) -> Slot[DeploymentMode]:
        return self.best_configuration.map(lambda row: row.deployment_mode)

    @property
    def search_coverage(self) -> Slot[SearchCoverageSummary]:
        return self.sweep.map(lambda search: search.search_coverage)

    def to_wire(
        self, outcome: _Record | None, *, diagnostics: bool, standalone_binding: Slot[ResolvedDeploymentBinding],
    ) -> dict[str, JsonTree]:
        winner = self.best_configuration
        best = winner.value.to_wire() if winner.present else None
        coverage = self.search_coverage
        result: dict[str, JsonTree] = {
            "deployment_mode": self.deployment_mode, "winner_mode": _nullable(self.winner_mode),
            "feasible": self.feasible, "search_coverage": coverage.value.to_wire() if coverage.present else {},
            "best_configuration": best, "best_pd": best if self.deployment_mode == "pd_disaggregated" else None,
            "best_colocated": best if self.deployment_mode == "colocated" else None,
            "runner_ups": [row.to_wire() for row in self.runner_ups], "deployment_outcome": outcome,
        }
        if diagnostics:
            result["infeasible_summary"] = [
                row.diagnostic_wire() for row in self.sweep.value.candidates[:TOP_BOTTLENECK_FAMILIES]
            ]
        if standalone_binding.present:
            result["standalone_deployment_binding"] = _wire_fields(standalone_binding.value)
        return result


@dataclass(frozen=True, slots=True)
class SolvedLaunchOptions:
    """Replay architecture and explicitly requested launch overrides, outside the v1 wire schema."""

    architecture: str
    quant: Slot[str]
    kv_cache_dtype: Slot[str]

    @classmethod
    def from_winner(cls, winner: _EvaluatedRole, options: _SweepOptions) -> SolvedLaunchOptions:
        match options.quant:
            case None:
                quant: Slot[str] = EMPTY_SLOT
            case str() as name:
                quant = Slot.of(name)
            case {"name": str() as name}:
                quant = Slot.of(name)
            case _:
                raise ModelingError("invalid_launch_quant_recipe")
        return cls(winner.origin.hardware_env.soc_arch, quant, _optional(options.kv_cache_dtype))


@dataclass(frozen=True, slots=True, kw_only=True)
class SolvedDeploymentReport:
    """Validated search, replay and coverage evidence for the selected track."""

    model: str
    hardware: str
    num_devices: int
    scenario: DeploymentScenario
    mode: SolveMode
    feature_track: str
    allow_unbound_formula: bool
    recommended_deployment: DeploymentRecommendation
    capacity_ledger: CapacityLedger
    memory_capacity_receipts: tuple[tuple[str, MemoryCapacityReceipt], ...]
    coverage_receipt: SolveCoverageReceipt
    pending_winner_materialization: int
    repro_cmd: str
    iso_sla_comparison: Slot[_IsoComparison] = EMPTY_SLOT
    infeasible_receipt: Slot[InfeasibleDiagnosticReceipt] = EMPTY_SLOT
    serving_plan: Slot[ServingPlanReceipt] = EMPTY_SLOT
    launch_options: Slot[SolvedLaunchOptions] = EMPTY_SLOT
    resolved_deployment_bindings: tuple[ResolvedDeploymentBinding, ...] = ()
    native_execution_readiness: Slot[NativeExecutionReadiness] = EMPTY_SLOT
    bottleneck_roofline: Slot[RooflineReport] = EMPTY_SLOT
    efficiency_4d: Slot[FrozenJsonMapping] = EMPTY_SLOT
    four_track_waterfall: Slot[_Waterfall] = EMPTY_SLOT
    exports: Slot[FrozenJsonMapping] = EMPTY_SLOT
    publication_status: Slot[Literal["deadline_exceeded", "completed_after_deadline"]] = EMPTY_SLOT

    @property
    def deployment_mode(self) -> DeploymentMode:
        return self.scenario.deployment_mode

    @property
    def feasible(self) -> bool:
        return self.recommended_deployment.feasible

    @property
    def best_configuration(self) -> Slot[EvaluatedDeploymentCandidate]:
        return self.recommended_deployment.best_configuration

    @property
    def domain_outcome(self) -> Literal["partial", "ok", "infeasible"]:
        if self.coverage_receipt.status != "complete" or self.pending_winner_materialization or self.publication_status.present:
            return "partial"
        return "ok" if self.feasible else "infeasible"

    @property
    def error_code(self) -> Slot[str]:
        if self.domain_outcome == "partial":
            return Slot.of("SIM_BUDGET_EXHAUSTED")
        if self.feasible:
            return EMPTY_SLOT
        reason = self.recommended_deployment.limiting_constraint
        if "hbm" in reason or "oom" in reason:
            return Slot.of("SIM_INFEASIBLE_HBM_OOM")
        return Slot.of("SIM_INFEASIBLE_SLA" if "sla" in reason else "SIM_NO_ADMISSIBLE_PLACEMENT")

    @property
    def deployment_outcome(self) -> Slot[DeploymentOutcome]:
        return self.recommended_deployment.outcome

    @property
    def sla_dimensions(self) -> tuple[SlaDimensionReceipt, ...]:
        search = self.recommended_deployment.sweep
        return search.value.sla_dimensions if search.present else ()

    def to_wire(self) -> dict[str, JsonTree]:
        """Project the deployment-solution/1 contract once, at the public API."""
        search = _nullable(self.recommended_deployment.sweep)
        outcome = search.outcome_wire(self.deployment_outcome.value) if search is not None else None
        standalone = self.deployment_mode in {"pd_prefill", "pd_decode"}
        bindings = self.resolved_deployment_bindings
        recommendation = self.recommended_deployment.to_wire(
            outcome, diagnostics=self.infeasible_receipt.present,
            standalone_binding=Slot(bindings) if standalone else EMPTY_SLOT,
        )
        candidates = search.candidates if search else ()
        floor = _nullable(search.fleet_weight_capacity) if search else None
        incumbent = _nullable(search.best_configuration) if search else None
        # The v1 receipt label differs from the canonical constraint for some
        # static and single-pool rejections. Keep that spelling on the wire.
        coverage = replace(
            self.coverage_receipt,
            candidate_results=tuple(row.receipt_for_wire() for row in candidates if row.candidate_receipt.present),
        )
        result: dict[str, JsonTree] = {
            "schema": SOLVE_SCHEMA, "mode": self.mode, "analysis_mode": self.mode,
            "feature_track": self.feature_track, "allow_unbound_formula": self.allow_unbound_formula,
            "deployment_mode": self.deployment_mode, "deployment_outcome": outcome,
            "domain_outcome": self.domain_outcome, "model": self.model, "hardware": self.hardware,
            "num_devices": self.num_devices, "scenario": self.scenario.to_wire(),
            "feasible": self.feasible, "recommended_deployment": recommendation,
            "capacity_ledger": self.capacity_ledger.to_wire(),
            "memory_capacity_receipts": {role: project_json(memory) for role, memory in self.memory_capacity_receipts},
            "coverage_receipt": _wire_fields(coverage),
            "four_track_waterfall": _nullable(self.four_track_waterfall.map(lambda item: item.to_wire())),
            "bottleneck_roofline": _nullable(self.bottleneck_roofline.map(lambda roof: roof.to_wire())),
            "completed_candidates": coverage.completed_candidates, "unresolved_candidates": coverage.unresolved_candidates,
            "best_feasible_so_far": incumbent.to_wire() if incumbent else None,
            "pareto_frontier": [row.to_wire() for row in search.pareto_frontier] if search else [],
            "pending_winner_materialization": self.pending_winner_materialization,
            "fleet_weight_capacity": search.fleet_capacity_wire() if search is not None else None,
            "pd_pool_summary": search.best_pd.value.pool_summary() if search and search.best_pd.present else None,
            "capability_gaps": [row.capability_gap.value.to_wire() for row in candidates if row.capability_gap.present],
            "repro_cmd": self.repro_cmd,
        }
        if self.iso_sla_comparison.present:
            result["iso_sla_comparison"] = self.iso_sla_comparison.value.to_wire()
        if self.error_code.present:
            result["error_code"] = self.error_code.value
        if self.infeasible_receipt.present or self.serving_plan.present:
            result["sla_dimensions"] = project_json(self.sla_dimensions)
        if self.infeasible_receipt.present:
            result["infeasible_receipt"] = project_json(self.infeasible_receipt.value)
        if self.serving_plan.present:
            best = self.best_configuration.value
            result.update(
                serving_plan=project_json(replace(self.serving_plan.value, coverage_receipt=Slot.of(coverage))),
                native_execution_readiness=self.native_execution_readiness.value.to_wire(),
                evaluated_feasible_dies=best.used_dies, serving_output_tps_per_die=_metric_value(best.serving_output_tps_per_die),
                input_tps=_metric_value(best.input_tps),
            )
            if not standalone:
                result["resolved_deployment_bindings"] = [_wire_fields(binding) for binding in bindings]
            if floor is not None and floor.min_required_dies_lower_bound == best.used_dies:
                result["min_feasible_dies"] = best.used_dies
        if self.efficiency_4d.present:
            result["efficiency_4d"] = self.efficiency_4d.value
        if self.exports.present:
            result["exports"] = self.exports.value
        if self.publication_status.present:
            result["publication_status"] = self.publication_status.value
        return {**plain_json_object(wire_mapping(project_json(result), "deployment_solution"))}


def _validate_solve_deployment_inputs(
    *,
    mode: str,
    deployment: str | None,
    deployment_mode: str | None,
    num_devices: int | None,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    pool_ssd_ratio: float,
    ssd_bw_gbps: float | None,
) -> tuple[SolveMode, DeploymentMode, float | None, float | None]:
    """Validate explicit deployment mode, SLA boundaries, and Domain-1 inputs."""
    solve_mode = _resolve_solve_mode(mode)
    if (
        deployment_mode is not None and deployment is not None
        and str(deployment_mode).strip().lower() != str(deployment).strip().lower()
    ):
        raise ModelingError(f"conflicting_deployment_mode:{deployment_mode}!={deployment}")
    declared_mode = deployment_mode if deployment_mode is not None else deployment
    dep_norm = validate_deployment_mode(JsonNull.NULL if declared_mode is None else declared_mode)
    tpot_required = dep_norm != "pd_prefill" and output_tokens != 1
    missing = [
        name for name, val in (
            ("num_devices", num_devices), ("prompt_tokens", prompt_tokens),
            ("output_tokens", output_tokens),
            *([] if not tpot_required else [("tpot_slo_ms", tpot_slo_ms)]),
        ) if val is None
    ]
    if float(pool_ssd_ratio) > 0.0 and ssd_bw_gbps is None:
        missing.append("ssd_bw_gbps")
    if missing:
        raise missing_scenario_error(missing)
    eff_ttft = None if dep_norm == "pd_decode" else ttft_slo_ms
    eff_tpot = None if dep_norm == "pd_prefill" or tpot_slo_ms is None else float(tpot_slo_ms)
    return solve_mode, dep_norm, eff_ttft, eff_tpot


class EfficiencyAnalyzer(Protocol):
    def __call__(
        self, case: CaseInput, /, *, primitive_table: PrimitiveTable | None,
        phase: Phase, scope: Scope, tokens: int, context: int, sequences: int | tuple[int, ...],
    ) -> Mapping[str, JsonTree]: ...


def solve_deployment(
    model: str | Mapping[str, JsonTree], hardware: str | Mapping[str, JsonTree] = "a3", *,
    num_devices: int | None = None, prompt_tokens: int | None = None,
    output_tokens: int | None = None, tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None, mtp_tokens: int | None = None,
    mtp_accept: float | None = None, kv_pooling: str | bool | None = "auto",
    deployment: str | None = None, deployment_mode: str | None = None,
    quant: str | Mapping[str, JsonTree] | None = None,
    kv_cache_dtype: str | None = None, indexer_kv_dtype: str | None = None,
    topology_preset: str | None = None, ranks_per_node: int | None = None,
    layers: int | None = None, max_sequences_per_dp: int | None = None,
    ablate_prs: bool = False, pool_dram_ratio: float | None = None,
    pool_ssd_ratio: float = 0.0, pool_prefix_hit_ratio: float = 0.0,
    ddr_bw_gbps: float | None = None, ssd_bw_gbps: float | None = None,
    kv_transfer_bw_gbps: float | None = None,
    kv_transfer_bytes_per_s: float | None = None,
    max_concurrency: int | None = None, arrival_rps: float | None = None,
    first_token_boundary: FirstTokenCommitBoundary = "prefill_commit", itl_slo_ms: float | None = None,
    budget_s: float | None = None, deadline_monotonic: Deadline | float | None = None,
    pinned_parallel: Mapping[str, int] | None = None,
    pinned_prefill_parallel: Mapping[str, int] | None = None,
    pinned_decode_parallel: Mapping[str, int] | None = None,
    raw_eager: bool = False, runtime_stack: str | Mapping[str, JsonTree] | None = None,
    optimizations: Sequence[str] = (), exclude_optimizations: Sequence[str] = (),
    xlsx_path: str | Path | None = None, trace_path: str | Path | None = None,
    compare_track: str | None = None, target_track: str | None = None,
    mode: str = "modeling", allow_unbound_formula: bool | None = None,
    primitive_table: PrimitiveTable | None = None,
    artifact_writer: SolveArtifactWriter | None = None,
    granted_workers: int | None = None,
    jobs: int | str | None = None,
    budget_controller: SolveBudgetController | None = None,
    efficiency_options: Mapping[str, JsonTree] | None = None,
    launch_runtime_binding: Mapping[str, JsonTree] | None = None,
    efficiency_analyzer: EfficiencyAnalyzer | None = None,
    winner_efficiency_projector: Callable[[EvaluatedOriginReceipt, StepRequest], Mapping[str, JsonTree]] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> dict[str, JsonTree]:
    """Solve a deployment and project the public deployment-solution/1 response."""
    return solve_deployment_typed(
        model=model, hardware=hardware, num_devices=num_devices, prompt_tokens=prompt_tokens,
        output_tokens=output_tokens, tpot_slo_ms=tpot_slo_ms, ttft_slo_ms=ttft_slo_ms, mtp_tokens=mtp_tokens,
        mtp_accept=mtp_accept, kv_pooling=kv_pooling, deployment=deployment, deployment_mode=deployment_mode,
        quant=quant, kv_cache_dtype=kv_cache_dtype, indexer_kv_dtype=indexer_kv_dtype,
        topology_preset=topology_preset, ranks_per_node=ranks_per_node, layers=layers,
        max_sequences_per_dp=max_sequences_per_dp, ablate_prs=ablate_prs, pool_dram_ratio=pool_dram_ratio,
        pool_ssd_ratio=pool_ssd_ratio, pool_prefix_hit_ratio=pool_prefix_hit_ratio, ddr_bw_gbps=ddr_bw_gbps,
        ssd_bw_gbps=ssd_bw_gbps, kv_transfer_bw_gbps=kv_transfer_bw_gbps,
        kv_transfer_bytes_per_s=kv_transfer_bytes_per_s, max_concurrency=max_concurrency,
        arrival_rps=arrival_rps, first_token_boundary=first_token_boundary, itl_slo_ms=itl_slo_ms,
        budget_s=budget_s, deadline_monotonic=deadline_monotonic, pinned_parallel=pinned_parallel,
        pinned_prefill_parallel=pinned_prefill_parallel, pinned_decode_parallel=pinned_decode_parallel,
        raw_eager=raw_eager, runtime_stack=runtime_stack, optimizations=optimizations,
        exclude_optimizations=exclude_optimizations, xlsx_path=xlsx_path, trace_path=trace_path,
        compare_track=compare_track, target_track=target_track, mode=mode,
        allow_unbound_formula=allow_unbound_formula, primitive_table=primitive_table,
        artifact_writer=artifact_writer, granted_workers=granted_workers, jobs=jobs,
        budget_controller=budget_controller, efficiency_options=efficiency_options,
        launch_runtime_binding=launch_runtime_binding, efficiency_analyzer=efficiency_analyzer,
        winner_efficiency_projector=winner_efficiency_projector, admission_mode=admission_mode,
    ).to_wire()


def solve_deployment_typed(
    model: str | Mapping[str, JsonTree], hardware: str | Mapping[str, JsonTree] = "a3", *,
    num_devices: int | None = None, prompt_tokens: int | None = None,
    output_tokens: int | None = None, tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None, mtp_tokens: int | None = None,
    mtp_accept: float | None = None, kv_pooling: str | bool | None = "auto",
    deployment: str | None = None, deployment_mode: str | None = None,
    quant: str | Mapping[str, JsonTree] | None = None,
    kv_cache_dtype: str | None = None, indexer_kv_dtype: str | None = None,
    topology_preset: str | None = None, ranks_per_node: int | None = None,
    layers: int | None = None, max_sequences_per_dp: int | None = None,
    ablate_prs: bool = False, pool_dram_ratio: float | None = None,
    pool_ssd_ratio: float = 0.0, pool_prefix_hit_ratio: float = 0.0,
    ddr_bw_gbps: float | None = None, ssd_bw_gbps: float | None = None,
    kv_transfer_bw_gbps: float | None = None,
    kv_transfer_bytes_per_s: float | None = None,
    max_concurrency: int | None = None, arrival_rps: float | None = None,
    first_token_boundary: FirstTokenCommitBoundary = "prefill_commit", itl_slo_ms: float | None = None,
    budget_s: float | None = None, deadline_monotonic: Deadline | float | None = None,
    pinned_parallel: Mapping[str, int] | None = None,
    pinned_prefill_parallel: Mapping[str, int] | None = None,
    pinned_decode_parallel: Mapping[str, int] | None = None,
    raw_eager: bool = False, runtime_stack: str | Mapping[str, JsonTree] | None = None,
    optimizations: Sequence[str] = (), exclude_optimizations: Sequence[str] = (),
    xlsx_path: str | Path | None = None, trace_path: str | Path | None = None,
    compare_track: str | None = None, target_track: str | None = None,
    mode: str = "modeling", allow_unbound_formula: bool | None = None,
    primitive_table: PrimitiveTable | None = None,
    artifact_writer: SolveArtifactWriter | None = None,
    granted_workers: int | None = None,
    jobs: int | str | None = None,
    budget_controller: SolveBudgetController | None = None,
    efficiency_options: Mapping[str, JsonTree] | None = None,
    launch_runtime_binding: Mapping[str, JsonTree] | None = None,
    efficiency_analyzer: EfficiencyAnalyzer | None = None,
    winner_efficiency_projector: Callable[[EvaluatedOriginReceipt, StepRequest], Mapping[str, JsonTree]] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> SolvedDeploymentReport:
    """One-shot deployment solver requiring explicit ``deployment_mode``."""
    effective_writer = artifact_writer if artifact_writer is not None else _DEFAULT_ARTIFACT_WRITER
    if effective_writer is None and (xlsx_path is not None or trace_path is not None):
        raise ModelingError("solve_artifacts_require_public_solve")
    eff_workers = _resolve_solve_workers(jobs, granted_workers)
    solve_mode, dep_norm, eff_ttft, eff_tpot = _validate_solve_deployment_inputs(
        mode=mode, deployment=deployment, deployment_mode=deployment_mode,
        num_devices=num_devices, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
        pool_ssd_ratio=pool_ssd_ratio, ssd_bw_gbps=ssd_bw_gbps,
    )
    compare_explicit = compare_track is not None
    explicit_target = (
        target_track is not None
        or allow_unbound_formula is True
        or (compare_explicit and solve_mode == "modeling")
    )
    if solve_mode == "simulation" and allow_unbound_formula:
        raise ModelingError("simulation_mode_forbids_unbound_formula_ops:solve_deployment")
    compare_track = normalize_feature_track(compare_track if compare_track is not None else "shipping")
    if raw_eager:
        compare_track = "eager"
    if target_track is not None:
        target_track = normalize_feature_track(target_track)
    elif explicit_target:
        target_track = "target"
    if allow_unbound_formula is True and target_track != "target":
        raise ModelingError("unbound_formula_requires_target_track")
    if allow_unbound_formula is None:
        allow_unbound_formula = solve_mode == "modeling" and target_track == "target"
    pd_mode = _resolve_kv_pooling_mode(kv_pooling)
    assert num_devices is not None and prompt_tokens is not None and output_tokens is not None
    shared_kw = _SweepOptions(
        admission_mode=admission_mode,
        num_devices=int(num_devices), prompt_tokens=int(prompt_tokens),
        output_tokens=int(output_tokens), ttft_sla_ms=eff_ttft, tpot_sla_ms=eff_tpot,
        deployment_mode=dep_norm, pd_transfer_mode=pd_mode, kv_transfer_bw_gbps=kv_transfer_bw_gbps,
        kv_transfer_bytes_per_s=kv_transfer_bytes_per_s, max_concurrency=max_concurrency,
        arrival_rps=arrival_rps, first_token_boundary=first_token_boundary, itl_sla_ms=itl_slo_ms,
        pool_dram_ratio=pool_dram_ratio, pool_ssd_ratio=pool_ssd_ratio,
        pool_prefix_hit_ratio=pool_prefix_hit_ratio, ddr_bw_gbps=ddr_bw_gbps,
        ssd_bw_gbps=ssd_bw_gbps, pinned_parallel=pinned_parallel,
        pinned_prefill_parallel=pinned_prefill_parallel, pinned_decode_parallel=pinned_decode_parallel,
        mtp_proposal_tokens=mtp_tokens, mtp_acceptance_length=mtp_accept,
        max_sequences_per_dp=max_sequences_per_dp, quant=quant, layers=layers,
        ranks_per_node=ranks_per_node, topology_preset=topology_preset,
        runtime_stack=runtime_stack, optimizations=optimizations,
        exclude_optimizations=exclude_optimizations, kv_cache_dtype=kv_cache_dtype,
        indexer_kv_dtype=indexer_kv_dtype, allow_unconstrained_ttft=(eff_ttft is None),
        granted_workers=eff_workers,
    )
    started = monotonic()
    active = (active_deadline.value if (active_deadline := ACTIVE_DEADLINE_MONO.get()).present else None)
    deadline = Deadline.from_monotonic(deadline_monotonic) if deadline_monotonic is not None else None
    if active is not None and (deadline is None or active < deadline.deadline_monotonic):
        inherited = Deadline.from_monotonic(active)
        deadline = inherited if deadline is None else inherited.tighter(deadline)
    if budget_s is None and deadline is None:
        declared = os.getenv("MINDIE_SIM_BUDGET_S")
        if declared is not None:
            budget_s = check_pos_float("budget_s", declared)
    if budget_s is not None:
        relative = Deadline.from_timeout(check_pos_float("budget_s", budget_s), cleanup_grace_s=0)
        deadline = relative if deadline is None else relative.tighter(deadline)
    if budget_controller is None:
        entry_rss_bytes = int(_current_rss_mb() * _BYTES_PER_MIB)
        budget_controller = _SolveBudget(
            started, deadline, entry_rss_bytes + _DEFAULT_SOLVE_RSS_GROWTH_BYTES,
            peak_rss_bytes=entry_rss_bytes,
        )
    token = ACTIVE_DEADLINE_MONO.set(Slot.of(deadline.deadline_monotonic) if deadline is not None else EMPTY_SLOT)
    try:
        return _solve_with_comparison(
            model, hardware, shared_kw=shared_kw, budget=budget_controller, deadline=deadline, primitive_table=primitive_table,
            solve_mode=solve_mode, kv_pooling=kv_pooling,
            compare_track=compare_track, target_track=target_track,
            allow_unbound_formula=allow_unbound_formula,
            efficiency_options=_EfficiencyOptions.decode(efficiency_options) if efficiency_options is not None else None,
            efficiency_analyzer=efficiency_analyzer, winner_efficiency_projector=winner_efficiency_projector,
            artifact_writer=effective_writer, xlsx_path=xlsx_path,
            trace_path=trace_path, ablate_prs=ablate_prs,
        )
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _search_deployment(
    model: _Spec, hardware: _Spec, *, shared_kw: _SweepOptions, budget: SolveBudgetController,
    deadline: Deadline | None, track: str, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = False,
) -> OptimalDeploymentReport | None:
    if not budget.can_spend_eval():
        return None
    ttft = shared_kw.ttft_sla_ms
    if shared_kw.deployment_mode in {"pd_prefill", "pd_disaggregated"} and ttft is None:
        # The prefill sizer's unconstrained endpoint requires a finite bound.
        ttft = float_info.max
    try:
        return solve_optimal_deployment_typed(
            model, hardware, feature_track=track, apply_target_envelope=apply_target_envelope,
            allow_unbound_formula=allow_unbound_formula, deadline_monotonic=deadline,
            ttft_sla_ms=ttft, raw_eager=track == "eager",
            admission_mode=shared_kw.admission_mode, num_devices=shared_kw.num_devices,
            prompt_tokens=shared_kw.prompt_tokens, output_tokens=shared_kw.output_tokens,
            tpot_sla_ms=shared_kw.tpot_sla_ms, deployment_mode=shared_kw.deployment_mode,
            pd_transfer_mode=shared_kw.pd_transfer_mode, kv_transfer_bw_gbps=shared_kw.kv_transfer_bw_gbps,
            kv_transfer_bytes_per_s=shared_kw.kv_transfer_bytes_per_s, max_concurrency=shared_kw.max_concurrency,
            arrival_rps=shared_kw.arrival_rps, first_token_boundary=shared_kw.first_token_boundary,
            itl_sla_ms=shared_kw.itl_sla_ms, pool_dram_ratio=shared_kw.pool_dram_ratio,
            pool_ssd_ratio=shared_kw.pool_ssd_ratio, pool_prefix_hit_ratio=shared_kw.pool_prefix_hit_ratio,
            ddr_bw_gbps=shared_kw.ddr_bw_gbps, ssd_bw_gbps=shared_kw.ssd_bw_gbps,
            pinned_parallel=shared_kw.pinned_parallel, pinned_prefill_parallel=shared_kw.pinned_prefill_parallel,
            pinned_decode_parallel=shared_kw.pinned_decode_parallel, mtp_proposal_tokens=shared_kw.mtp_proposal_tokens,
            mtp_acceptance_length=shared_kw.mtp_acceptance_length, max_sequences_per_dp=shared_kw.max_sequences_per_dp,
            quant=shared_kw.quant, layers=shared_kw.layers, ranks_per_node=shared_kw.ranks_per_node,
            topology_preset=shared_kw.topology_preset, runtime_stack=shared_kw.runtime_stack,
            optimizations=shared_kw.optimizations, exclude_optimizations=shared_kw.exclude_optimizations,
            kv_cache_dtype=shared_kw.kv_cache_dtype, indexer_kv_dtype=shared_kw.indexer_kv_dtype,
            allow_unconstrained_ttft=shared_kw.allow_unconstrained_ttft, granted_workers=shared_kw.granted_workers,
        )
    except TimeoutError as exc:
        if budget.can_spend_eval():
            raise
        record_degraded("SIM_BUDGET_EXHAUSTED", type(exc).__name__, component="sim.solve")
        return None
    finally:
        _reclaim_sweep_memory()


def _infeasible_receipt(
    solved: OptimalDeploymentReport, reason: str, failed_memory: MemoryCapacityReceipt | None,
    argv: list[str],
) -> InfeasibleDiagnosticReceipt:
    tried = tuple(sorted({row.used_dies for row in solved.candidates if row.used_dies > 0}))
    required = usable = None
    floor = solved.fleet_weight_capacity
    if reason == "fleet_checkpoint_hbm_oom" and floor.present:
        required = floor.value.single_copy_required_bytes * floor.value.role_copies
        usable = floor.value.usable_hbm_bytes_per_die * solved.num_devices
        argv = list(argv)
        argv[argv.index("--num-devices") + 1] = str(floor.value.min_required_dies_lower_bound)
    elif failed_memory is not None:
        required = max(failed_memory.total_used_bytes, failed_memory.load_peak_hbm_bytes)
        usable = failed_memory.usable_hbm_budget_bytes
    elif "hbm" in reason or "oom" in reason:
        witness = next((
            row.rank_capacity_failure.value for row in solved.candidates
            if row.limiting_constraint == reason and row.rank_capacity_failure.present
        ), None)
        if witness is not None:
            required, usable = witness.required_bytes, witness.usable_bytes
    return InfeasibleDiagnosticReceipt(
        reason, tried,
        Slot.of(required / BYTES_PER_GIB) if required is not None else EMPTY_SLOT,
        Slot.of(usable / BYTES_PER_GIB) if usable is not None else EMPTY_SLOT,
        EMPTY_SLOT, shlex.join(argv), floor.map(lambda receipt: receipt.min_required_dies_lower_bound),
        floor.map(lambda receipt: receipt.lower_bound_basis),
    )


def _comparison(
    before: _IsoSlaState, after: _IsoSlaState, *, feasible: bool, partial: bool,
    reason: str, mode: SolveMode, allow_unbound_formula: bool,
) -> _IsoComparison:
    status: Literal["infeasible", "partial", "compared"]
    comparison_reason: Slot[str]
    if not feasible and not partial:
        status, comparison_reason = "infeasible", Slot.of(reason)
        after = replace(after, status="infeasible", reason=reason)
    elif partial or before.status in {"partial", "budget_incomplete"}:
        status, comparison_reason = "partial", Slot.of("SIM_BUDGET_EXHAUSTED")
    elif before.status != "feasible":
        status, comparison_reason = "infeasible", Slot.of(before.reason)
    else:
        status, comparison_reason = "compared", EMPTY_SLOT
    return _IsoComparison(
        status, comparison_reason, after.track, mode, allow_unbound_formula, Slot.of(before), Slot.of(after),
    )


def _reproduction_args(model_id: str, sku: str, solve_mode: SolveMode, shared_kw: _SweepOptions) -> list[str]:
    argv = [
        "mindie", "sim", "ceiling",
        "--model", model_id,
        "--hardware", sku,
        "--deployment-mode", shared_kw.deployment_mode,
        "--num-devices", str(shared_kw.num_devices),
        "--prompt-tokens", str(shared_kw.prompt_tokens),
        "--output-tokens", str(shared_kw.output_tokens),
        "--solve-mode", solve_mode,
    ]
    if shared_kw.admission_mode != SimulationAdmissionMode.CERTIFIED_SHIPPING:
        argv.extend(("--admission-tier", "structural_probe"))
    for flag, value in (
        ("--ttft-slo-ms", shared_kw.ttft_sla_ms),
        ("--tpot-slo-ms", shared_kw.tpot_sla_ms),
        ("--layers", shared_kw.layers),
        ("--quant", shared_kw.quant if isinstance(shared_kw.quant, str) else None),
        ("--max-num-seqs", shared_kw.max_sequences_per_dp),
        ("--kv-cache-dtype", shared_kw.kv_cache_dtype),
        ("--indexer-kv-dtype", shared_kw.indexer_kv_dtype),
        ("--ranks-per-node", shared_kw.ranks_per_node),
        ("--topology-preset", shared_kw.topology_preset),
        ("--stack", shared_kw.runtime_stack if isinstance(shared_kw.runtime_stack, str) else None),
    ):
        if value is not None:
            argv.extend((flag, str(value)))
    return argv


def _materialize_roles(
    solved: OptimalDeploymentReport | None, shared_kw: _SweepOptions, budget: SolveBudgetController,
    primitive_table: PrimitiveTable | None, *, target_envelope: bool, export_requested: bool,
) -> tuple[tuple[_EvaluatedRole, ...], int]:
    if solved is None or not solved.feasible:
        return (), 0
    evaluated: list[_EvaluatedRole] = []
    role_cases = _winner_role_cases(solved)
    for source in role_cases:
        if not budget.can_spend_eval():
            break
        replay_start = monotonic()
        try:
            item = _evaluated_role(
                source, solved, prompt=shared_kw.prompt_tokens, output=shared_kw.output_tokens,
                primitive_table=primitive_table, apply_target_envelope=target_envelope,
                admission_mode=shared_kw.admission_mode,
                retain_plan=export_requested and source.purpose == "representative",
            )
        except TimeoutError as exc:
            if budget.can_spend_eval():
                raise
            record_degraded("SIM_BUDGET_EXHAUSTED", type(exc).__name__, component="sim.solve")
            break
        budget.record_eval(elapsed_ms=(monotonic() - replay_start) * MS_PER_SECOND,
                           aggregate_rss_bytes=int(_current_rss_mb() * _BYTES_PER_MIB))
        evaluated.append(item)
    return tuple(evaluated), len(role_cases) - len(evaluated)


def _solve_with_comparison(
    model: _Spec, hardware: _Spec, *, shared_kw: _SweepOptions, budget: SolveBudgetController,
    deadline: Deadline | None, primitive_table: PrimitiveTable | None, solve_mode: SolveMode,
    kv_pooling: str | bool | None, compare_track: str, target_track: str | None,
    allow_unbound_formula: bool, efficiency_options: _EfficiencyOptions | None,
    efficiency_analyzer: EfficiencyAnalyzer | None,
    winner_efficiency_projector: _EfficiencyProjector | None, artifact_writer: SolveArtifactWriter | None,
    xlsx_path: str | Path | None, trace_path: str | Path | None, ablate_prs: bool,
) -> SolvedDeploymentReport:
    track = target_track if target_track is not None else compare_track
    target_envelope = solve_mode == "modeling" and track == "target"
    dep_norm = shared_kw.deployment_mode
    search_deployment = functools.partial(
        _search_deployment, model, hardware, shared_kw=shared_kw, budget=budget,
        deadline=deadline,
    )
    solved = search_deployment(
        track=track, apply_target_envelope=target_envelope,
        allow_unbound_formula=allow_unbound_formula,
    )
    search = solved.search_coverage if solved is not None else None
    prompt, output = shared_kw.prompt_tokens, shared_kw.output_tokens
    num_devices = shared_kw.num_devices
    best = _nullable(solved.best_configuration) if solved is not None else None
    export_requested = xlsx_path is not None or trace_path is not None
    evaluated, pending_materialization = _materialize_roles(
        solved, shared_kw, budget, primitive_table, target_envelope=target_envelope, export_requested=export_requested,
    )
    coverage = budget.finalize(
        covered_frontier_count=len(solved.pareto_frontier) if solved is not None else 0,
        unresolved_candidates=search.unresolved_candidates if search is not None else 1,
        beam_pruned_frontier=search.beam_pruned_frontier if search is not None else 0,
        proof_excluded_domains=("all_placements_fleet_weight_capacity",) if search and search.fleet_excluded else (),
        candidates_pruned_static=search.static_rejected if search is not None else 0,
    )
    coverage = replace(
        coverage, completed_candidates=search.exact_evaluated if search is not None else 0,
        candidate_results=solved.candidate_results if solved is not None else (),
    )
    scenario = DeploymentScenario(
        prompt, output, _optional(shared_kw.ttft_sla_ms), _optional(shared_kw.tpot_sla_ms), dep_norm,
        _optional(kv_pooling), _optional(shared_kw.max_concurrency), _optional(shared_kw.max_sequences_per_dp),
        _optional(shared_kw.arrival_rps),
    )
    model_id = solved.model if solved is not None else model if isinstance(model, str) else "inline"
    sku = solved.hardware if solved is not None else hardware if isinstance(hardware, str) else "inline"
    argv = _reproduction_args(model_id, sku, solve_mode, shared_kw)
    repro_cmd = shlex.join(argv)
    partial = coverage.status != "complete" or bool(pending_materialization)
    winner = _representative(evaluated) if evaluated and not pending_materialization else None
    replay_sla = _target_replay_sla(winner, best, shared_kw)
    failed_memory = next((item.origin.memory for item in evaluated if not item.origin.memory.fits_hbm), None)
    veto: Slot[_ReplayVeto] = EMPTY_SLOT
    if failed_memory is not None:
        veto = Slot.of("hbm_oom")
    elif replay_sla is not None and replay_sla.status == "FAIL":
        veto = Slot.of("target_replay_ttft_sla" if replay_sla.metric == "ttft_ms" else "target_replay_tpot_sla")
    if best is not None and winner is None and not pending_materialization:
        raise ModelingError("deployment_winner_without_replay")
    recommendation = DeploymentRecommendation.after_replay(dep_norm, solved, veto=veto, partial=partial)
    feasible, reason = recommendation.feasible, recommendation.limiting_constraint
    ledger = CapacityLedger(tuple(PoolCapacity.measure(row, best) for row in evaluated) if best else ())
    before_solved = None
    comparison = None
    if target_track is not None:
        before_solved = (
            solved if compare_track == track and not target_envelope
            else search_deployment(track=compare_track)
        )
        before = _iso_sla_state(before_solved, compare_track)
        after = _iso_sla_state(
            solved, track, winner, replay_sla,
            composed_decode_ramp=target_envelope and output > 1 and dep_norm != "pd_prefill",
        )
        comparison = _comparison(
            before, after, feasible=feasible, partial=partial, reason=reason, mode=solve_mode,
            allow_unbound_formula=allow_unbound_formula,
        )
    elif feasible and not pending_materialization:
        comparison = _IsoComparison(
            "single_plan" if solve_mode == "simulation" else "unavailable",
            Slot.of("shipping_deployment_evaluated" if solve_mode == "simulation" else "target_deployment_not_requested"),
            track, solve_mode, allow_unbound_formula,
        )
    solution = SolvedDeploymentReport(
        model=model_id, hardware=sku, num_devices=num_devices, scenario=scenario, mode=solve_mode,
        feature_track=track, allow_unbound_formula=allow_unbound_formula, recommended_deployment=recommendation,
        capacity_ledger=ledger, memory_capacity_receipts=tuple((row.memory_role, row.origin.memory) for row in evaluated),
        coverage_receipt=coverage, pending_winner_materialization=pending_materialization,
        repro_cmd=repro_cmd, iso_sla_comparison=_optional(comparison),
    )
    if partial and (not feasible or pending_materialization):
        return solution
    assert solved is not None
    if not feasible:
        return replace(solution, infeasible_receipt=Slot.of(_infeasible_receipt(solved, reason, failed_memory, argv)))
    assert best is not None and winner is not None
    receipt, bindings = _serving_plan(evaluated, best, coverage, repro_cmd, num_devices)
    solution = replace(
        solution, serving_plan=Slot.of(receipt), resolved_deployment_bindings=bindings,
        launch_options=Slot.of(SolvedLaunchOptions.from_winner(winner, shared_kw)),
        native_execution_readiness=Slot.of(_probe_native_readiness()),
        bottleneck_roofline=Slot.of(_origin_roofline(winner)),
    )
    if (
        (efficiency_analyzer is not None or winner_efficiency_projector is not None)
        and efficiency_options is not None and budget.can_spend_eval()
    ):
        try:
            efficiency = _winner_efficiency_4d(
                evaluated, efficiency_options, primitive_table, prompt, efficiency_analyzer,
                winner_efficiency_projector,
            )
            solution = replace(solution, efficiency_4d=Slot.of(efficiency))
        except TimeoutError as exc:
            if deadline is None or not deadline.is_expired():
                raise
            record_degraded("SIM_OPTIONAL_ANALYSIS_DEADLINE", type(exc).__name__, component="sim.solve")
    if not ablate_prs and not export_requested:
        return solution
    _reclaim_sweep_memory()
    try:
        if ablate_prs:
            waterfall = _compare_feature_tracks_clean(winner, shared_kw.runtime_stack)
            solution = replace(solution, four_track_waterfall=Slot.of(waterfall))
        if export_requested:
            assert artifact_writer is not None
            exports = _publish_winner(
                sweep=solved, before=before_solved, winner=winner, plan=receipt, model=model, hardware=hardware,
                options=shared_kw, budget=budget, primitive_table=primitive_table, artifact_writer=artifact_writer,
                xlsx_path=xlsx_path, trace_path=trace_path, compare_track=compare_track, track=track, mode=solve_mode,
            )
            solution = replace(solution, exports=Slot.of(exports))
    except TimeoutError as exc:
        if deadline is None or not deadline.is_expired():
            raise
        if not export_requested:
            record_degraded("SIM_OPTIONAL_ANALYSIS_DEADLINE", type(exc).__name__, component="sim.solve")
            return solution
        record_degraded("SIM_BUDGET_EXHAUSTED", type(exc).__name__, component="sim.solve")
        return replace(solution, publication_status=Slot.of("deadline_exceeded"))
    if export_requested and deadline is not None and deadline.is_expired():
        return replace(solution, publication_status=Slot.of("completed_after_deadline"))
    return solution


@dataclass(frozen=True, slots=True)
class StepGeometry:
    phase: Phase
    scope: Scope
    tokens: int
    context: int
    sequences: int | tuple[int, ...]

    @classmethod
    def from_request(cls, request: StepRequest) -> StepGeometry:
        return cls(request.phase, request.scope, request.tokens, request.context, request.sequences)

    def to_wire(self) -> dict[str, JsonTree]:
        return _wire_fields(self)


@dataclass(frozen=True, slots=True)
class RooflineFamily:
    family: str
    recipe: str
    duration_ms: float
    exposed_ms: float
    share_of_step: float
    cube_mfu: float
    vec_mfu: float
    mbu: float
    link_util: float

    def to_wire(self) -> dict[str, JsonTree]:
        return _wire_fields(self)


@dataclass(frozen=True, slots=True)
class RooflineReport:
    geometry: StepGeometry
    step_ms: float
    cube_mfu: float
    vec_mfu: float
    mbu: float
    link_util: float
    roofline_efficiency: Metric[float]
    top_families: tuple[RooflineFamily, ...]

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "geometry": self.geometry.to_wire(), "step_ms": self.step_ms,
            "roofline": {
                "cube_mfu": self.cube_mfu, "vec_mfu": self.vec_mfu, "mbu": self.mbu,
                "link_util": self.link_util, "cv_overlap": None,
                "roofline_efficiency": _metric_value(self.roofline_efficiency),
            },
            "top_families": [item.to_wire() for item in self.top_families],
        }


def _origin_roofline(winner: _EvaluatedRole) -> RooflineReport:
    summary = winner.origin.summary
    request = winner.request
    lead_families: dict[tuple[str, str], list[EvaluatedKernelReceipt]] = defaultdict(list)
    exposed_by_family: dict[tuple[str, str], float] = defaultdict(float)
    key: tuple[str, str]
    for kernel in winner.origin.kernels:
        key = kernel.family, kernel.implementation_id or kernel.aclnn_symbol
        exposed_by_family[key] += kernel.exposed_us
        if kernel.occurrence_key[0] == 0:
            lead_families[key].append(kernel)
    durations = {key: sum(row.duration_us for row in lead_families[key]) for key in exposed_by_family}
    top_families: list[RooflineFamily] = []
    # Include every family so the rows account for the full exposed device time.
    def family_order(key: tuple[str, str]) -> tuple[float, tuple[str, str]]:
        return -durations[key], key

    def weighted(
        rows: Sequence[EvaluatedKernelReceipt], duration: float, measure: Callable[[EvaluatedKernelReceipt], float],
    ) -> float:
        if not duration:
            return 0.0
        return round(sum(measure(row) * row.duration_us for row in rows) / duration, RATIO_DIGITS)

    for key in sorted(durations, key=family_order):
        duration = durations[key]
        rows = lead_families[key]
        top_families.append(RooflineFamily(
            key[0], key[1], duration / US_PER_MS, exposed_by_family[key] / US_PER_MS,
            duration / summary.step_span_us if summary.step_span_us else 0.0,
            weighted(rows, duration, lambda row: row.mfu), weighted(rows, duration, lambda row: row.vec_mfu),
            weighted(rows, duration, lambda row: row.mbu), weighted(rows, duration, lambda row: row.link_util),
        ))
    return RooflineReport(
        StepGeometry.from_request(request), summary.step_span_us / US_PER_MS,
        summary.mfu, summary.vec_mfu, summary.mbu, summary.link_util,
        Metric.present(summary.l_star_step_us / summary.step_span_us) if summary.step_span_us else Metric.unobserved(),
        tuple(top_families),
    )


@dataclass(frozen=True, slots=True)
class _EfficiencyOptions:
    phase: Phase
    scope: Slot[Scope] = EMPTY_SLOT
    sequences: Slot[int | tuple[int, ...]] = EMPTY_SLOT
    tokens: Slot[int] = EMPTY_SLOT
    context: Slot[int] = EMPTY_SLOT

    @classmethod
    def decode(cls, raw: _Record) -> _EfficiencyOptions:
        unknown = sorted(set(raw) - {"phase", "scope", "sequences", "tokens", "context"})
        if unknown:
            raise ModelingError(f"unknown_efficiency_options:{','.join(unknown)}")
        match raw:
            case {"phase": ("prefill" | "decode" | "denoise_step" | "text_encode" | "vae_decode" | "vision_encode") as phase}:
                pass
            case {"phase": invalid}:
                raise ModelingError(f"invalid_efficiency_phase:{invalid}")
            case _:
                raise ModelingError("missing_efficiency_phase")
        scope: Slot[Scope] = EMPTY_SLOT
        match raw:
            case {"scope": ("model" | "body") as value}:
                scope = Slot.of(value)
            case {"scope": invalid}:
                raise ModelingError(f"invalid_efficiency_scope:{invalid}")

        def count(item: JsonTree, minimum: int) -> int:
            if type(item) is not int or item < minimum:
                raise ModelingError(f"invalid_efficiency_integer:{item!r}")
            return item

        sequences: Slot[int | tuple[int, ...]] = EMPTY_SLOT
        if "sequences" in raw:
            value_or_array = raw["sequences"]
            if isinstance(value_or_array, Sequence) and not isinstance(value_or_array, str):
                if not value_or_array:
                    raise ModelingError("empty_efficiency_sequences")
                sequences = Slot.of(tuple(count(item, 0) for item in value_or_array))
            else:
                sequences = Slot.of(count(value_or_array, 1))
        return cls(
            phase, scope, sequences,
            Slot.of(count(raw["tokens"], 1)) if "tokens" in raw else EMPTY_SLOT,
            Slot.of(count(raw["context"], 0)) if "context" in raw else EMPTY_SLOT,
        )

    def geometry(self, request: StepRequest, prompt: int) -> StepGeometry:
        same_phase = request.phase == self.phase
        return StepGeometry(
            self.phase, self.scope.value_or(request.scope),
            self.tokens.value_or(request.tokens if same_phase else prompt if self.phase == "prefill" else 1),
            self.context.value_or(request.context if same_phase else 0 if self.phase == "prefill" else prompt),
            self.sequences.value_or(request.sequences if same_phase else 1),
        )


def _winner_efficiency_4d(
    evaluated: Sequence[_EvaluatedRole], options: _EfficiencyOptions, primitive_table: PrimitiveTable | None, prompt: int,
    analyze_efficiency_4d: EfficiencyAnalyzer | None, project_origin: _EfficiencyProjector | None,
) -> FrozenJsonMapping:
    winner = next((item for item in evaluated if item.request.phase == options.phase), _representative(evaluated))
    request = winner.request
    geometry = options.geometry(request, prompt)
    if project_origin is not None and geometry == StepGeometry.from_request(request):
        return _freeze_external(project_origin(winner.origin, request))
    if analyze_efficiency_4d is None:
        raise ModelingError("efficiency_override_requires_analyzer")
    return _freeze_external(analyze_efficiency_4d(
        winner.case, primitive_table=primitive_table, phase=geometry.phase, scope=geometry.scope,
        tokens=geometry.tokens, context=geometry.context, sequences=geometry.sequences,
    ))


__all__ = [
    "SOLVE_SCHEMA", "VALID_SOLVE_MODES", "CapacityLedger", "DeploymentRecommendation", "RooflineReport",
    "SolvedDeploymentReport", "SolvedLaunchOptions", "solve_deployment", "solve_deployment_typed",
]
