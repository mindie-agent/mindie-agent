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
from collections.abc import Callable, Iterable, Mapping, Sequence
from ctypes import CDLL
from dataclasses import asdict, dataclass, replace
from math import inf
from pathlib import Path
from sys import float_info
from time import monotonic
from typing import Literal, Protocol, TypeAlias, TypedDict

from mindie_agent.contracts.ir.capability import (
    CapabilityGap,
    QualificationContext,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.types import DeploymentRole, KvTransferProtocol, MeshAxisName
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.dfx_progress import _current_rss_mb
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.compose import FeatureTrackComposeOptions
from mindie_agent.sim.feature_mechanisms import normalize_feature_track
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import FirstTokenCommitBoundary, canonical_sha256
from mindie_agent.sim.ir.feature_plan import CaptureBucketSet, EngineFeatureEssenceIR
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    RepresentativeDetailRef,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.sla_ramp import (
    SolveBudgetController,
    SolveCandidateReceipt,
    SolveCoverageReceipt,
)
from mindie_agent.sim.ir.stack_protocol import SealedDeploymentDecoder, ServingStackAdapter
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.optimization.ladder import solve_target_step_receipt
from mindie_agent.sim.prediction.runtime.accel_build import build_accel
from mindie_agent.sim.prediction.runtime.accel_loader import _check_library
from mindie_agent.sim.prediction.runtime.accel_tables import Arena
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.rewrite.schema import RewritePlan
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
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
from mindie_agent.sim.schema.scenario import (
    DeploymentMode,
    missing_scenario_error,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.stack import STACK_HOOKS, LaunchConfigIngress
from mindie_agent.sim.schema.step import (
    CaseInput,
    EngineStepReceipt,
    Phase,
    ReplayOptions,
    Scope,
    StepRequest,
)
from mindie_agent.sim.sweep.mapreduce import (
    GRANTED_WORKERS_ENV,
    MAX_GRANTED_WORKERS,
    MIN_GRANTED_WORKERS,
    resolve_granted_workers,
    resolve_jobs,
)
from mindie_agent.sim.sweep.pd import (
    _SWEEP_TARGET_LADDER_TRIALS,
    _prefill_prefix_split,
    _prefill_workspace_tokens,
    _reclaim_sweep_memory,
    canonical_deployment_row_key,
    solve_optimal_deployment,
)
from mindie_agent.sim.sweep.resize import check_pos_float

compare_feature_tracks = CanonicalOriginSpine.compare_feature_tracks
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
discover_layer_cohorts = CanonicalOriginSpine.discover_layer_cohorts
parse_case = CanonicalOriginSpine.parse_case


def _native_execution_readiness() -> dict[str, bool | str | None]:
    reasons: list[str] = []
    c11_available = native_step_verified = abi_snapshot_ready = False
    try:
        status = build_accel(check_only=True)
        path = status.get("cache_path")
        c11_available = bool(status.get("ok") and status.get("library_ready") and isinstance(path, str) and path)
        if c11_available and isinstance(path, str):
            library = CDLL(path)
            _check_library(library, status)
            arena = Arena(library)
            try:
                arena.configure((1.0,), (1,), (0,))
                arena.submit(((1, 0, 0, 1, 0, 0.0, 0.0, 0.0, ((0, 1.0, inf, ()),)),))
                elapsed, _, steps, completed, _ = arena.run(0.0, inf, inf, 8)
                native_step_verified = elapsed == 1.0 and steps > 0 and completed == 1
            finally:
                arena.close()
            if not native_step_verified:
                reasons.append("native_step_unverified")
        else:
            reasons.append(str(status.get("reason") or "c11_library_unavailable"))
    except TimeoutError:
        raise
    except (OSError, RuntimeError, MemoryError) as error:
        reasons.append(f"native_probe_failed:{type(error).__name__}")

    try:
        archs = registered_soc_archs()
        registry = resolve_abi_registry()
        abi_snapshot_ready = all(arch in registry.archs and registry.get_snapshot(arch).entries for arch in archs)
        if not abi_snapshot_ready:
            reasons.append("abi_snapshots_incomplete")
    except TimeoutError:
        raise
    except (OSError, ValueError) as error:
        reasons.append(f"abi_snapshot_probe_failed:{type(error).__name__}")

    return {
        "c11_available": c11_available,
        "native_step_verified": native_step_verified,
        "abi_snapshot_ready": abi_snapshot_ready,
        "backend": "c11_accel" if native_step_verified else "python_fallback",
        "reason": ", ".join(reasons) or None,
    }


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


def _resolve_solve_mode(mode: str | None) -> str:
    norm = str(mode or "modeling").strip().lower()
    if norm not in VALID_SOLVE_MODES:
        raise ModelingError(f"invalid_solve_mode:{mode}")
    return norm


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


@dataclass(slots=True)
class _SolveBudget:
    start: float
    deadline: Deadline | None
    rss_limit_bytes: int
    realized_evals: int = 0
    peak_rss_bytes: int = 0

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


_LAUNCH_AXES: tuple[MeshAxisName, ...] = ("tp", "dp", "ep", "pp", "dcp", "pcp")


_Record: TypeAlias = Mapping[str, JsonTree]
_Spec: TypeAlias = str | _Record
_LaunchValue: TypeAlias = JsonTree | PhysicalKernelPlan | Iterable[ResolvedDeploymentBinding | JsonTree]
_RewriteInput: TypeAlias = RewritePlan | Mapping[str, PlainJsonValue] | str | Path
_ExportValue: TypeAlias = JsonTree | StepRequest | tuple[EvaluatedOriginReceipt, PhysicalKernelPlan]
_ExportSource: TypeAlias = Mapping[str, _ExportValue]
_EfficiencyProjector: TypeAlias = Callable[[EvaluatedOriginReceipt, StepRequest], _Record]


class _SweepOptions(TypedDict):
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
    raw_eager: bool
    runtime_stack: _Spec | None
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    allow_unconstrained_ttft: bool
    granted_workers: int


def _record(value: JsonTree) -> _Record:
    if isinstance(value, Mapping):
        return value
    if value is None:
        return {}
    raise ModelingError("deployment_expected_record")


def _records(value: JsonTree) -> tuple[_Record, ...]:
    if value is None:
        return ()
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(_record(item) for item in value)
    raise ModelingError("deployment_expected_rows")


def _integer(value: _LaunchValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"deployment_expected_integer:{value!r}")


def _number(value: JsonTree) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(f"deployment_expected_number:{value!r}")


def _text(value: JsonTree) -> str:
    if isinstance(value, str):
        return value
    raise ModelingError(f"deployment_expected_text:{value!r}")


def _metric_float(value: JsonTree) -> Metric[float]:
    return Metric.unobserved() if value is None else Metric.present(_number(value))


def _metric_int(value: JsonTree) -> Metric[int]:
    return Metric.unobserved() if value is None else Metric.present(_integer(value))


class StackPolicyUnshippable(ModelingError):
    def __init__(self, gaps: tuple[CapabilityGap, ...]) -> None:
        self.gaps = gaps
        super().__init__("stack_policy_shipping_ineligible:" + ",".join(gap.gap_id for gap in gaps))


def qualify_launch_binding(
    adapter: ServingStackAdapter[LaunchConfigIngress], role_facts: Mapping[str, _LaunchValue], role: DeploymentRole, *,
    arch: str, first_rank: int, runtime: Mapping[str, JsonTree], policy: EngineFeatureEssenceIR | None,
    available_abi_symbols: frozenset[str], intent: str,
) -> ResolvedDeploymentBinding:
    """Qualify the effective capture and routing policy before sealing the deployment binding."""
    phase: Phase = "prefill" if role == "pd_prefill" else "decode"
    effective = policy or EngineFeatureEssenceIR()
    if policy is None and (kv_format := role_facts.get("kv_cache_dtype")):
        effective = replace(effective, kv_cache=replace(effective.kv_cache, kv_quant_format_id=str(kv_format)))
    if role_facts.get("deployment_mode") == "pd_disaggregated" and effective.kv_cache.kv_transfer.protocol == KvTransferProtocol.NONE:
        transport = replace(effective.kv_cache.kv_transfer, protocol=KvTransferProtocol.HCCS_DIRECT)
        effective = replace(effective, kv_cache=replace(effective.kv_cache, kv_transfer=transport))
    if effective.capture.mode_by_phase:
        modes = dict(effective.capture.mode_by_phase)
        phases: tuple[Phase, ...] = ("prefill", "decode")
        for capture_phase in phases:
            modes.setdefault(capture_phase, effective.capture.mode)
        effective = replace(effective, capture=replace(effective.capture, mode_by_phase=tuple(modes.items())))
    model_facts: dict[str, int | float | bool | str] = {
        "is_moe": bool(role_facts.get("is_moe", _integer(role_facts.get("ep") or 1) > 1)),
        "has_mla": bool(role_facts.get("has_mla")),
        "is_sparse": bool(role_facts.get("is_sparse")),
        "first_rank": first_rank,
        "operating_batch_size": _integer(role_facts.get("b_goodput_opt") or role_facts.get("b_feasible") or role_facts.get("max_num_seqs") or 1),
        "checkpoint_ref": str(runtime.get("model_path") or role_facts.get("model_path")
                              or role_facts.get("model_ref") or "/weights/<CHECKPOINT>"),
        "host": str(runtime.get("host") or ""),
        "port": _integer(runtime.get("port") or 0),
        "kv_connector": str(runtime.get("kv_connector") or role_facts.get("kv_connector") or ""),
    }
    if max_model_len := runtime.get("max_model_len") or role_facts.get("max_model_len") or role_facts.get("seq_len"):
        model_facts["max_model_len"] = _integer(max_model_len)
    if weight_format := role_facts.get("weight_format"):
        model_facts["weight_format"] = str(weight_format)
    match intent:
        case "evaluate" | "solve_shipping" | "solve_target" | "emit_launch" as launch_intent:
            pass
        case _:
            raise ModelingError(f"invalid_launch_intent:{intent}")
    catalog = adapter.capability_catalog(adapter.default_stack_revision)
    context = QualificationContext(
        stack_id=catalog.stack_id, stack_revision=catalog.stack_revision, track="shipping", phase=phase,
        role=role, hw_arch=arch, mesh_axis_sizes=tuple((axis, _integer(role_facts.get(axis) or 1)) for axis in _LAUNCH_AXES),
        model_facts=tuple(model_facts.items()), available_abi_symbols=available_abi_symbols, launch_intent=launch_intent,
    )
    qualified = adapter.qualify_policy(effective, context)
    if not qualified.eligible_for_shipping:
        raise StackPolicyUnshippable(qualified.gaps)
    return adapter.resolve_deployment_binding(qualified, context)


@dataclass(frozen=True, slots=True)
class _EvaluatedRole:
    role: DeploymentRole
    case: Mapping[str, JsonTree]
    request: StepRequest
    origin: EvaluatedOriginReceipt
    binding: ResolvedDeploymentBinding | None
    plan: PhysicalKernelPlan | None = None
    target_replay: EngineStepReceipt | None = None


def _winner_role_cases(solved: _Record) -> tuple[tuple[DeploymentRole, _Record], ...]:
    match solved["winner_mode"]:
        case "pd_disaggregated":
            return (("pd_prefill", _record(solved["prefill_case"])), ("pd_decode", _record(solved["decode_case"])))
        case "colocated" | "pd_prefill" | "pd_decode" as role:
            return ((role, _record(solved["recommended_case"])),)
        case mode:
            raise ModelingError(f"invalid_winner_mode:{mode}")


def _qualify_role(
    adapter: ServingStackAdapter[LaunchConfigIngress], case: Case, *,
    arch: str, policy: EngineFeatureEssenceIR, abi_symbols: Iterable[str],
    role: DeploymentRole, mode: str, sequences: int, first_rank: int,
    max_model_len: int, runtime_binding: _Record | None,
) -> ResolvedDeploymentBinding:
    parallel = case.runtime.parallel
    capture = policy.capture
    prefill_mode = next((mode for phase, mode in capture.mode_by_phase if phase == "prefill"), capture.mode)
    if prefill_mode == "full" and case.runtime.supports_full_prefill_capture and not case.runtime.engine_feature_essence.present:
        sizes = case.runtime.graph_capture_keys or case.runtime.graph_buckets
        if sizes and not any(bucket.domain == "prefill_tokens" for bucket in capture.bucket_sets):
            buckets = (*capture.bucket_sets, CaptureBucketSet("prefill_tokens", "tokens", sizes))
            policy = replace(policy, capture=replace(capture, bucket_sets=buckets))
    facts: dict[str, JsonTree] = {
        "tp": parallel.tp, "dp": parallel.dp, "ep": parallel.ep, "pp": parallel.pp,
        "dcp": parallel.dcp, "pcp": parallel.pcp, "deployment_mode": mode,
        "is_moe": any(layer.ffn == "moe" for layer in case.model.layer_plans),
        "max_model_len": max_model_len, "b_goodput_opt": sequences,
    }
    if case.model.quant.present:
        facts["weight_format"] = case.model.quant.value.weight_format
    launch_runtime = runtime_binding or {}
    role_labels = {"pd_prefill": "prefill", "pd_decode": "decode"}
    role_keys = {*role_labels, *role_labels.values(), "colocated"}
    runtime = {key: value for key, value in launch_runtime.items() if key not in role_keys}
    runtime.update(_record(launch_runtime.get(role_labels.get(role, role)) or launch_runtime.get(role)))
    return qualify_launch_binding(
        adapter, facts, role, arch=arch, first_rank=first_rank, runtime=runtime, policy=policy,
        available_abi_symbols=frozenset(abi_symbols), intent="solve_shipping",
    )


def _qualify_pd_roles(
    prefill: Case, decode: Case, _prefill_instances: int, _decode_instances: int, _mode: str, *,
    runtime_binding: _Record | None, admission_mode: SimulationAdmissionMode,
) -> tuple[ResolvedDeploymentBinding, ...]:
    bindings: list[ResolvedDeploymentBinding] = []
    roles: tuple[tuple[Case, DeploymentRole, Phase], ...] = (
        (prefill, "pd_prefill", "prefill"), (decode, "pd_decode", "decode"),
    )
    for case, role, phase in roles:
        spine = CanonicalOriginSpine(case)
        env = spine.resolve_environment(StepRequest(phase, scope="model", admission_mode=admission_mode))
        adapter = STACK_HOOKS.get().get_adapter(env.stack_policy.stack_id)
        if not isinstance(adapter, ServingStackAdapter):
            return ()
        bindings.append(_qualify_role(
            adapter, case, arch=env.hardware.soc_arch, policy=env.feature_plan.essence,
            abi_symbols=env.abi_snapshot.available_symbols, role=role, mode="pd_disaggregated",
            sequences=case.runtime.max_num_seqs, first_rank=0,
            max_model_len=case.runtime.max_model_len, runtime_binding=runtime_binding,
        ))
    return tuple(bindings)


def _evaluated_role(
    raw_case: _Record, solved: _Record, *, role: DeploymentRole, first_rank: int, prompt: int, output: int,
    primitive_table: PrimitiveTable | None, runtime_binding: _Record | None,
    track: str, admission_mode: SimulationAdmissionMode, retain_plan: bool = False, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = False, rewrite_plan: _RewriteInput | None = None,
) -> _EvaluatedRole:
    spine = CanonicalOriginSpine(parse_case(raw_case), primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT)
    best = _record(solved["best_configuration"])
    phase: Phase
    if role == "pd_prefill" or (role == "colocated" and output == 1):
        phase = "prefill"
        query, context = _resolve_prefill_tokens_and_context(solved, spine.case, prompt)
        tokens = _prefill_workspace_tokens(spine.case, query)
        context += query - tokens
        sequences = 1
    else:
        phase, context = "decode", prompt
        tokens, _ = _resolve_speculative_tokens(
            spine.case, output_budget=output, tokens_per_seq=None, emitted_tokens_per_seq=None,
        )
        sequences = _integer(best.get("b_goodput_opt") or best.get("b_feasible") or 1)
    request = StepRequest(phase=phase, scope="model", tokens=tokens, context=context, sequences=sequences,
                          admission_mode=admission_mode)
    target_replay = None
    if apply_target_envelope:
        deadline = ACTIVE_DEADLINE_MONO.get()
        target_replay = solve_target_step_receipt(
            spine.case, request, spine=spine,
            primitive_table=spine.primitive_table.value if spine.primitive_table.present else None,
            replay=ReplayOptions(deadline_mono=deadline),
            comparison_policy="diagnostic_unconstrained" if rewrite_plan is not None else "monotonic_optimization",
            rewrite_plan=rewrite_plan, max_trials=_SWEEP_TARGET_LADDER_TRIALS,
            allow_unbound_formula=allow_unbound_formula,
        )
        target = target_replay.stages[-1]
        if target.status != "committed":
            raise ModelingError(f"target_step_{target.status}:{target.rejection_reason}")
    env = spine.resolve_environment(request)
    adapter = STACK_HOOKS.get().get_adapter(env.stack_policy.stack_id)
    sealed = next((item for item in _records(best.get("resolved_deployment_bindings")) if item["role"] == role), None)
    binding = None
    if sealed is not None:
        binding = (adapter.decode_deployment_binding(normalize_json_object(sealed))
                   if isinstance(adapter, SealedDeploymentDecoder)
                   else ResolvedDeploymentBinding.from_replay_row(sealed))
    elif track == "shipping" and not apply_target_envelope and isinstance(adapter, ServingStackAdapter):
        binding = _qualify_role(
            adapter, spine.case, arch=env.hardware.soc_arch, policy=env.feature_plan.essence,
            abi_symbols=env.abi_snapshot.available_symbols, role=role, mode=_text(solved["winner_mode"]),
            sequences=sequences, first_rank=first_rank,
            max_model_len=prompt + output, runtime_binding=runtime_binding,
        )
    if binding is not None and env.hardware.runtime_env.present:
        runtime = env.hardware.runtime_env.value
        expansion_by_comm = dict(binding.hccl_expansion_by_comm)
        process_mode = expansion_by_comm.get("process", runtime.hccl_op_expansion_mode)
        if process_mode != runtime.hccl_op_expansion_mode:
            runtime_fields = _record(raw_case["runtime"])
            settings = _record(runtime_fields.get("metadata"))
            declared = {**_record(settings.get("runtime_env")), "HCCL_OP_EXPANSION_MODE": process_mode}
            raw_case = {**raw_case, "runtime": {**runtime_fields, "metadata": {**settings, "runtime_env": declared}}}
            spine = CanonicalOriginSpine(parse_case(raw_case), primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT)
            env = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    if binding is not None:
        plan = replace(plan, resolved_deployment_sha256=binding.binding_sha256)
    origin = spine.evaluate(plan, request.scope)
    return _EvaluatedRole(role, raw_case, request, origin, binding, plan if retain_plan else None, target_replay)


def _memory_ledger(evaluated: Sequence[_EvaluatedRole], best: _Record | None) -> dict[str, JsonTree]:
    if not evaluated:
        return {"role": "none", "feasible": False}
    assert best is not None

    def project(row: _EvaluatedRole) -> dict[str, JsonTree]:
        memory = row.origin.memory
        return {
            "role": row.role, "hbm_capacity_gib": round(memory.installed_hbm_bytes / BYTES_PER_GIB, GIB_DIGITS),
            "weights_gib": round(memory.weights_bytes / BYTES_PER_GIB, GIB_DIGITS),
            "workspace_gib": round(memory.workspace_bytes / BYTES_PER_GIB, GIB_DIGITS),
            "kv_per_seq_gib": memory.kv_cache_bytes / (seqs if isinstance(seqs := row.request.sequences, int) else sum(seqs)) / BYTES_PER_GIB,
            "free_hbm_headroom_gib": round(memory.headroom_bytes / BYTES_PER_GIB, GIB_DIGITS),
            "max_seqs_per_dp_vram": best.get("b_vram_max"),
            "configured_max_num_seqs": best.get("configured_max_num_seqs"),
            "feasible": memory.fits_hbm,
        }

    if len(evaluated) == 1:
        return project(evaluated[0])
    prefill, decode = map(project, evaluated)
    return {**decode, "prefill": prefill, "decode": decode, "feasible": prefill["feasible"] and decode["feasible"]}


def _plan_identity(row: _Record) -> str:
    if identity := row.get("plan_sha256"):
        return _text(identity)
    key: tuple[JsonTree, ...] = canonical_deployment_row_key(row)
    return canonical_sha256(key)


def _shipping_challengers(solved: _Record, winner: _Record | None) -> list[_Record]:
    if winner is None:
        return []
    seen = {_plan_identity(winner)}
    runners: list[_Record] = []
    for row in _records(solved.get("ranked_candidates", solved.get("candidates"))):
        if not row.get("feasible") or (identity := _plan_identity(row)) in seen:
            continue
        seen.add(identity)
        runners.append(row)
        if len(runners) == TOP_RUNNER_UPS:
            break
    return runners


def _decode_sla_dimension(item: _Record) -> SlaDimensionReceipt:
    match item:
        case {
            "metric": ("ttft_ms" | "tpot_ms" | "step_latency_ms") as metric,
            "delivery_boundary": ("device_commit" | "client_delivery") as delivery,
            "rv": ("queue_wait" | "sojourn" | "step_latency") as rv,
            "status": ("PASS" | "FAIL" | "UNRESOLVED" | "UNCONSTRAINED") as status,
            "tail_status": ("certified" | "unresolved_tail" | "not_applicable") as tail,
            "proof_status": ("observed" | "certified" | "unresolved") as proof,
            "applicable": bool(applicable),
        }:
            target = item["target"]
            observed = _metric_float(item["observed"]) if applicable or item["observed"] is not None else Metric.not_applicable()
            return SlaDimensionReceipt(
                metric, _number(item["quantile"]), _text(item["context_basis"]), delivery, rv,
                EMPTY_SLOT if target is None else Slot.of(_number(target)), observed, status,
                _integer(item["sample_count"]), _number(item["effective_sample_count"]),
                _metric_float(item["ci_halfwidth_ms"]), tail, _text(item["evidence_ref"]), applicable, proof,
            )
        case _:
            raise ModelingError("invalid_deployment_sla_dimension")


def _serving_plan(
    evaluated: Sequence[_EvaluatedRole], best: _Record, challengers: Sequence[_Record],
    coverage: SolveCoverageReceipt, repro_cmd: str, allocated_dies: int,
) -> tuple[ServingPlanReceipt, tuple[ResolvedDeploymentBinding, ...]]:
    winner = evaluated[-1]
    origin = winner.origin
    summary = origin.summary
    bindings = tuple(row.binding for row in evaluated if row.binding is not None)
    deployment_hashes = tuple(row.origin.resolved_deployment_sha256 for row in evaluated)
    workload_hashes = tuple(row.origin.workload_binding_sha256 for row in evaluated)
    kernel = next(iter(origin.kernels), None)
    detail = RepresentativeDetailRef(
        origin.receipt_sha256, winner.role, 0, kernel.occurrence_key[2] if kernel else 0,
        canonical_sha256(kernel.occurrence_key) if kernel else "",
    )
    sla_dimensions = tuple(_decode_sla_dimension(item) for item in _records(best.get("sla_dimensions")))
    certified_batch: Metric[int] = Metric.unobserved()
    match best:
        case {"b_sla_certified_global": True, "b_sla_max": int(batch)} if not isinstance(batch, bool):
            certified_batch = Metric.present(batch)
    kpis = StepKpiReceipt(
        step_span_ns=summary.step_span_ns, idle_or_wait_ns=summary.idle_or_wait_ns,
        step_l_star_ns=round(summary.l_star_step_us * NS_PER_US),
        step_conservation_err_ns=summary.step_conservation_err_ns, waterfall_residual_ns=Metric.unobserved(),
        allocated_dies=allocated_dies, used_dies=_integer(best.get("used_dies", summary.used_dies)),
        exposed_cube_ns=round(summary.exposed_cube_us * NS_PER_US),
        exposed_vector_ns=round(summary.exposed_vector_us * NS_PER_US),
        exposed_hbm_ns=round(summary.exposed_hbm_us * NS_PER_US),
        exposed_comm_ns=round(summary.exposed_comm_us * NS_PER_US),
        exposed_aicpu_ns=round(summary.exposed_aicpu_us * NS_PER_US),
        exposed_host_bubble_ns=round(summary.exposed_host_bubble_us * NS_PER_US),
        goodput_cluster_tps=_metric_float(best.get("goodput_cluster_tps")),
        input_tps=_metric_float(best.get("input_tps")),
        serving_output_tps_per_die=_metric_float(best.get("serving_output_tps_per_die")),
        serving_window_ns=Metric.unobserved() if (window := best.get("serving_window_ms")) is None else
        Metric.present(round(_number(window) * NS_PER_MS)),
        sla_dimensions=sla_dimensions,
        sla_verdict="PASS" if any(item.status == "PASS" for item in sla_dimensions) else "UNCONSTRAINED",
        goodput_tps_per_allocated_die=_metric_float(best.get("goodput_tps_per_allocated_die")),
        passing_output_tps_per_allocated_die=_metric_float(best.get("passing_output_tps_per_allocated_die")),
        tpot_mean_ctx_ms=_metric_float(best.get("tpot_mean_ctx_ms")),
        tpot_tail_ctx_ms=_metric_float(best.get("tpot_tail_ctx_ms")),
        ttft_service_ms=_metric_float(best.get("ttft_ms")),
        b_active_per_dp=_metric_int(winner.request.sequences),
        b_sla_max=certified_batch, b_sla_certified_global=certified_batch.status == "present",
        b_goodput_opt=_metric_int(best.get("b_goodput_opt")), b_vram_max=_metric_int(best.get("b_vram_max")),
        cube_mfu_pct=Metric.present(summary.mfu * PCT_SCALE),
        vec_mfu_pct=Metric.present(summary.vec_mfu * PCT_SCALE),
        hbm_mbu_pct=Metric.present(summary.mbu * PCT_SCALE),
        link_util_pct=Metric.present(summary.link_util * PCT_SCALE),
    )
    return ServingPlanReceipt(
        origin.receipt_sha256, str(challengers[0].get("origin_receipt_sha256") or "") if challengers else "",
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
        rewrite_plan: _RewriteInput | None = None,
    ) -> dict[str, JsonTree]: ...


def _evaluate_winner_analysis(
    *,
    solved: Mapping[str, JsonTree],
    before_solved: _ExportSource,
    after_solved: _ExportSource | None,
    model: str | Mapping[str, JsonTree],
    hardware: str | Mapping[str, JsonTree],
    runtime_stack: _Spec | None,
    prompt: int,
    output: int,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    layers: int | None,
    quant: str | Mapping[str, JsonTree] | None,
    kv_cache_dtype: str | None,
    indexer_kv_dtype: str | None,
    topology_preset: str | None,
    ranks_per_node: int | None,
    mtp_accept: float | None,
    ablate_prs: bool,
    artifact_writer: SolveArtifactWriter | None,
    xlsx_path: str | Path | None,
    trace_path: str | Path | None,
    compare_track: str,
    target_track: str,
    mode: str,
    rewrite_plan: _RewriteInput | None = None,
    winner: _EvaluatedRole,
) -> tuple[dict[str, JsonTree] | None, dict[str, JsonTree] | None]:
    """Compute the optional feature ablations and publish sealed winner exports."""
    parsed_rec = parse_case(winner.case)
    best = _record(solved["best_configuration"])
    win_mtp = _integer(best.get("mtp_proposal_tokens") or 0)
    request = winner.request
    win_phase, win_tokens, win_context, win_seq, win_scope = (
        request.phase, request.tokens, request.context, request.sequences, request.scope,
    )
    win_role = winner.role
    cohort_plan = discover_layer_cohorts(parsed_rec)
    par = parsed_rec.runtime.parallel
    full_model_layers = int(parsed_rec.model.layers)
    max_seqs = int(parsed_rec.runtime.max_num_seqs)
    max_batched = parsed_rec.runtime.max_num_batched_tokens
    acceptance = parsed_rec.runtime.mtp_acceptance_length
    rec_accept = acceptance.value if acceptance.present else None
    del parsed_rec
    _reclaim_sweep_memory()
    wf_kw = FeatureTrackComposeOptions(
        tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=par.cp,
        parallel="fixed", layers=layers, quant=quant,
        kv_cache_dtype=kv_cache_dtype, indexer_kv_dtype=indexer_kv_dtype,
        topology_preset=topology_preset, ranks_per_node=ranks_per_node,
        prompt_tokens=prompt, output_tokens=output,
        ttft_slo_ms=(None if win_role == "pd_decode" else ttft_slo_ms),
        tpot_slo_ms=(None if win_role == "pd_prefill" else tpot_slo_ms),
        max_num_seqs=max_seqs, max_num_batched_tokens=max_batched,
        mtp_proposal_tokens=win_mtp, role=win_role,
        homogeneous_graph_reuse="auto",
    )
    if win_mtp > 0:
        eff_accept = mtp_accept if mtp_accept is not None else rec_accept
        if eff_accept is None:
            raise ModelingError(f"speculative_acceptance_length_required:{win_role}:K={win_mtp}")
        wf_kw["mtp_acceptance_length"] = float(eff_accept)
    waterfall = None
    if ablate_prs:
        if not isinstance(win_seq, int):
            raise ModelingError("solve_feature_ablation_requires_uniform_sequences")
        waterfall = compare_feature_tracks(
            model, hardware=hardware, runtime_stack=runtime_stack,
            phase=win_phase, tokens=win_tokens, context=win_context,
            sequences=win_seq, scope=win_scope, ablate_prs=True, admission_mode=request.admission_mode,
            **wf_kw,
        )
        waterfall["structural_cohorts"] = len(cohort_plan.cohorts)
        waterfall["full_model_layers"] = full_model_layers
    export_kw = plain_json_object(normalize_json_object(wf_kw))
    exports = (
        artifact_writer(
            model=model, hardware=hardware,
            runtime_stack=runtime_stack if runtime_stack is not None else STACK_HOOKS.get().default_stack_id,
            wf_kw=export_kw, before_solved=before_solved, after_solved=after_solved,
            prompt_tokens=prompt, output_tokens=output, scope=win_scope,
            xlsx_path=xlsx_path, trace_path=trace_path,
            compare_track=compare_track, target_track=target_track,
            mode=mode, rewrite_plan=rewrite_plan,
        )
        if artifact_writer is not None and (xlsx_path is not None or trace_path is not None) else None
    )
    return waterfall, exports


def _infeasible_candidate_summary(solved: Mapping[str, JsonTree]) -> list[dict[str, JsonTree]]:
    return [
        {
            "mode": row.get("deployment_mode"),
            "parallel": row.get("parallel") or row.get("decode_parallel"),
            "reason": row.get("infeasible_reason"),
            "effective_tpot_ms": row.get("effective_tpot_ms"),
            "ttft_ms": row.get("ttft_ms"),
            "sla_dimensions": row.get("sla_dimensions", []),
            "rank_capacity_failure": row.get("rank_capacity_failure"),
            "b_vram_max": row.get("b_vram_max"),
        }
        for row in _records(solved.get("candidates"))[:TOP_BOTTLENECK_FAMILIES]
    ]


def _iso_sla_state(
    solved: _Record | None, track: str, winner: _EvaluatedRole | None = None, replay_sla: _Record | None = None,
) -> dict[str, JsonTree]:
    if solved is None:
        return {"track": track, "status": "partial", "reason": "SIM_BUDGET_EXHAUSTED"}
    outcome = _record(solved["deployment_outcome"])
    best = _record(solved["best_configuration"])
    state: dict[str, JsonTree] = {
        "track": track, "status": outcome["status"], "reason": outcome["limiting_constraint"],
        "winner_mode": solved["winner_mode"], "parallel": best.get("decode_parallel") or best.get("parallel"),
        "b_feasible": best.get("b_feasible"), "ttft_ms": outcome["verified_ttft_ms"],
        "effective_tpot_ms": outcome["verified_tpot_ms"], "sla_dimensions": outcome["sla_dimensions"],
        "sustainable_tps_per_die": best.get("sustainable_tps_per_die"),
    }
    if winner is not None and winner.target_replay is not None:
        target = winner.target_replay.stages[-1]
        state["replay"] = {
            "execution_key_sha256": target.execution_key_sha256, "plan_sha256": target.plan_sha256,
            "phase": winner.request.phase, "step_ms": target.span_ns / NS_PER_MS,
            "sla_dimension": replay_sla,
        }
    elif winner is not None:
        state["replay"] = {
            "origin_receipt_sha256": winner.origin.receipt_sha256,
            "phase": winner.request.phase,
            "step_ms": winner.origin.summary.step_span_us / US_PER_MS,
        }
    return state


class _ReplaySla(TypedDict):
    metric: str
    target: float
    observed: float
    status: str


def _candidate_receipt(item: _Record) -> SolveCandidateReceipt:
    match item["disposition"]:
        case "exact_pass" | "exact_fail" | "static_rejection" | "capability_gap" | "unresolved" as disposition:
            return SolveCandidateReceipt(
                _text(item["candidate_id"]), disposition, _text(item.get("limiting_constraint", "")),
            )
        case disposition:
            raise ModelingError(f"invalid_candidate_disposition:{disposition}")


def _target_replay_sla(
    winner: _EvaluatedRole | None, best: _Record | None, shared_kw: _SweepOptions,
) -> _ReplaySla | None:
    if winner is None or winner.target_replay is None:
        return None
    assert best is not None
    measured = winner.target_replay.stages[-1].span_ns / NS_PER_MS
    if winner.request.phase == "prefill":
        metric, limit = "ttft_ms", shared_kw["ttft_sla_ms"]
        complete = winner.request.tokens == best["effective_prefill_tokens"]
    else:
        metric, limit = "tpot_ms", shared_kw["tpot_sla_ms"]
        measured /= _number(best["avg_accepted_tokens"])
        complete = False
    if limit is None:
        return None
    # A single replay can refute the limit. Full chunked TTFT and decode
    # across the output-context ramp require more than this one observation.
    status = "FAIL" if measured > limit else "PASS" if complete else "UNRESOLVED"
    return {"metric": metric, "target": limit, "observed": measured, "status": status}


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
) -> tuple[str, DeploymentMode, float | None, float | None]:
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
    mode: str = "modeling", rewrite_plan: _RewriteInput | None = None, allow_unbound_formula: bool | None = None,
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
    """One-shot deployment solver requiring explicit ``deployment_mode``."""
    if artifact_writer is None and (xlsx_path is not None or trace_path is not None):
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
        or rewrite_plan is not None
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
    elif explicit_target and rewrite_plan is None:
        target_track = "target"
    elif rewrite_plan is not None:
        target_track = compare_track
    if allow_unbound_formula is True and target_track != "target" and rewrite_plan is None:
        raise ModelingError("unbound_formula_requires_target_track_or_rewrite_plan")
    if allow_unbound_formula is None:
        allow_unbound_formula = solve_mode == "modeling" and (target_track == "target" or rewrite_plan is not None)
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
        ranks_per_node=ranks_per_node, topology_preset=topology_preset, raw_eager=raw_eager,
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
        solution = _solve_with_comparison(
            model, hardware, shared_kw=shared_kw, budget=budget_controller, deadline=deadline, primitive_table=primitive_table,
            solve_mode=solve_mode, kv_pooling=kv_pooling,
            compare_track=compare_track, target_track=target_track, rewrite_plan=rewrite_plan,
            allow_unbound_formula=allow_unbound_formula,
            efficiency_options=efficiency_options, launch_runtime_binding=launch_runtime_binding,
            efficiency_analyzer=efficiency_analyzer, winner_efficiency_projector=winner_efficiency_projector,
            artifact_writer=artifact_writer, xlsx_path=xlsx_path,
            trace_path=trace_path, ablate_prs=ablate_prs,
        )
        return {**plain_json_object(wire_mapping(project_json(solution), "deployment_solution"))}
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _search_deployment(
    model: _Spec, hardware: _Spec, *, shared_kw: _SweepOptions, budget: SolveBudgetController,
    deadline: Deadline | None, track: str, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = False, rewrite_plan: _RewriteInput | None = None,
    runtime_binding: _Record | None,
) -> _Record | None:
    if not budget.can_spend_eval():
        return None
    sweep_kw = shared_kw.copy()
    sweep_kw["raw_eager"] = track == "eager"
    binding_resolver = None
    if sweep_kw["deployment_mode"] == "pd_disaggregated" and track == "shipping" and not apply_target_envelope:
        binding_resolver = functools.partial(
            _qualify_pd_roles, runtime_binding=runtime_binding, admission_mode=sweep_kw["admission_mode"],
        )
    if sweep_kw["deployment_mode"] in {"pd_prefill", "pd_disaggregated"} and sweep_kw["ttft_sla_ms"] is None:
        # A standalone prefill case requires a finite TTFT value even for unrestricted sizing.
        sweep_kw["ttft_sla_ms"] = float_info.max
    try:
        solved: dict[str, JsonTree] = solve_optimal_deployment(
            model, hardware, feature_track=track, apply_target_envelope=apply_target_envelope,
            allow_unbound_formula=allow_unbound_formula, rewrite_plan=rewrite_plan,
            deadline_monotonic=deadline, binding_resolver=binding_resolver, **sweep_kw,
        )
        return solved
    except TimeoutError as exc:
        if budget.can_spend_eval():
            raise
        record_degraded("SIM_BUDGET_EXHAUSTED", type(exc).__name__, component="sim.solve")
        return None
    finally:
        _reclaim_sweep_memory()


def _solve_with_comparison(
    model: _Spec, hardware: _Spec, *, shared_kw: _SweepOptions, budget: SolveBudgetController,
    deadline: Deadline | None, primitive_table: PrimitiveTable | None, solve_mode: str,
    kv_pooling: str | bool | None, compare_track: str, target_track: str | None,
    rewrite_plan: _RewriteInput | None, allow_unbound_formula: bool, efficiency_options: _Record | None,
    launch_runtime_binding: _Record | None, efficiency_analyzer: EfficiencyAnalyzer | None,
    winner_efficiency_projector: _EfficiencyProjector | None, artifact_writer: SolveArtifactWriter | None,
    xlsx_path: str | Path | None, trace_path: str | Path | None, ablate_prs: bool,
) -> dict[str, JsonTree]:
    track = target_track if target_track is not None else compare_track
    target_envelope = rewrite_plan is not None or (solve_mode == "modeling" and track == "target")
    dep_norm = shared_kw["deployment_mode"]
    # The prefill sweep's external-plan policy is incompatible with EngineStepReceipt.
    # Size on the selected track and verify the supplied plan at the winning geometry.
    rewrite_at_winner = rewrite_plan is not None and dep_norm in {"colocated", "pd_prefill"}
    search_deployment = functools.partial(
        _search_deployment, model, hardware, shared_kw=shared_kw, budget=budget,
        deadline=deadline, runtime_binding=launch_runtime_binding,
    )
    solved = search_deployment(
        track=track, apply_target_envelope=target_envelope and not rewrite_at_winner,
        allow_unbound_formula=allow_unbound_formula,
        rewrite_plan=None if rewrite_at_winner else rewrite_plan,
    )
    search = _record(solved.get("search_coverage")) if solved is not None else {}
    frontier = _records(solved.get("pareto_frontier")) if solved is not None else ()
    prompt, output = shared_kw["prompt_tokens"], shared_kw["output_tokens"]
    num_devices = shared_kw["num_devices"]
    configuration = solved.get("best_configuration") if solved is not None else None
    best = _record(configuration) if configuration is not None else None
    evaluated: list[_EvaluatedRole] = []
    gaps: tuple[CapabilityGap, ...] = ()
    unresolved = _integer(search.get("unresolved_candidates", int(solved is None)))
    pending_materialization = 0
    role_cases = _winner_role_cases(solved) if solved is not None and best is not None else ()
    export_requested = xlsx_path is not None or trace_path is not None
    first_rank = 0
    for role, raw_case in role_cases:
        assert solved is not None and best is not None
        if not budget.can_spend_eval():
            pending_materialization = len(role_cases) - len(evaluated)
            break
        replay_start = monotonic()
        try:
            item = _evaluated_role(
                raw_case, solved, role=role, first_rank=first_rank, prompt=prompt, output=output,
                primitive_table=primitive_table, runtime_binding=launch_runtime_binding, track=track,
                apply_target_envelope=target_envelope, allow_unbound_formula=allow_unbound_formula,
                rewrite_plan=rewrite_plan, admission_mode=shared_kw["admission_mode"],
                retain_plan=export_requested and role == role_cases[-1][0],
            )
        except StackPolicyUnshippable as exc:
            gaps = exc.gaps
            break
        except TimeoutError as exc:
            if budget.can_spend_eval():
                raise
            record_degraded("SIM_BUDGET_EXHAUSTED", type(exc).__name__, component="sim.solve")
            pending_materialization = len(role_cases) - len(evaluated)
            break
        budget.record_eval(elapsed_ms=(monotonic() - replay_start) * MS_PER_SECOND,
                           aggregate_rss_bytes=int(_current_rss_mb() * _BYTES_PER_MIB))
        evaluated.append(item)
        if item.binding is not None:
            first_rank += _integer(best.get("prefill_used_dies") or len(item.binding.ordered_ranks))
    origin_fits = bool(evaluated) and all(item.origin.memory.fits_hbm for item in evaluated)
    efficiency = None
    coverage = budget.finalize(
        covered_frontier_count=len(frontier),
        unresolved_candidates=unresolved,
        beam_pruned_frontier=_integer(search.get("beam_pruned_frontier", 0)),
        proof_excluded_domains=("all_placements_fleet_weight_capacity",) if (
            solved is not None and _record(solved["deployment_outcome"])["limiting_constraint"] == "fleet_checkpoint_hbm_oom"
        ) else (),
        candidates_pruned_static=_integer(search.get("static_rejected", 0)),
    )
    scenario: dict[str, JsonTree] = {
        "prompt_tokens": prompt, "output_tokens": output,
        "ttft_slo_ms": shared_kw["ttft_sla_ms"], "tpot_slo_ms": shared_kw["tpot_sla_ms"],
        "deployment_mode": dep_norm, "kv_pooling": kv_pooling,
        "max_concurrency": shared_kw["max_concurrency"], "max_sequences_per_dp": shared_kw["max_sequences_per_dp"],
        "arrival_rps": shared_kw["arrival_rps"],
    }
    model_id = _text(solved["model"]) if solved is not None else model if isinstance(model, str) else "inline"
    sku = _text(solved["hardware"]) if solved is not None else hardware if isinstance(hardware, str) else "inline"
    argv = ["mindie", "sim", "solve", "--model", model_id, "--hardware", sku,
            "--deployment-mode", dep_norm, "--num-devices", str(num_devices),
            "--prompt-tokens", str(prompt), "--output-tokens", str(output), "--mode", solve_mode]
    if shared_kw["admission_mode"] != SimulationAdmissionMode.CERTIFIED_SHIPPING:
        argv.extend(("--admission-mode", shared_kw["admission_mode"].value))
    if compare_track != "shipping" or target_track is not None:
        argv.extend(("--compare-track", compare_track))
    if target_track is not None:
        argv.extend(("--target-track", target_track))
    for flag, value in (
        ("--ttft-slo-ms", scenario["ttft_slo_ms"]), ("--tpot-slo-ms", scenario["tpot_slo_ms"]),
        ("--layers", shared_kw["layers"]), ("--quant", shared_kw["quant"]),
        ("--max-sequences-per-dp", shared_kw["max_sequences_per_dp"]),
        ("--max-concurrency", shared_kw["max_concurrency"]), ("--arrival-rps", shared_kw["arrival_rps"]),
        ("--kv-pooling", shared_kw["pd_transfer_mode"]), ("--kv-transfer-bw-gbps", shared_kw["kv_transfer_bw_gbps"]),
        ("--kv-transfer-bytes-per-s", shared_kw["kv_transfer_bytes_per_s"]),
        ("--kv-cache-dtype", shared_kw["kv_cache_dtype"]), ("--indexer-kv-dtype", shared_kw["indexer_kv_dtype"]),
        ("--ranks-per-node", shared_kw["ranks_per_node"]), ("--topology-preset", shared_kw["topology_preset"]),
    ):
        if value is not None:
            argv.extend((flag, str(value)))
    if shared_kw["raw_eager"]:
        argv.append("--raw-eager")
    repro_cmd = shlex.join(argv)
    coverage = replace(
        coverage, completed_candidates=_integer(search.get("exact_evaluated", 0)),
        candidate_results=tuple(_candidate_receipt(item) for item in _records(solved.get("candidate_results")))
        if solved is not None else (),
    )
    partial = coverage.status != "complete" or bool(pending_materialization)
    winner = evaluated[-1] if evaluated and len(evaluated) == len(role_cases) else None
    replay_sla = _target_replay_sla(winner, best, shared_kw)
    replay_sla_failed = replay_sla is not None and replay_sla["status"] == "FAIL"
    failed_memory = next((item.origin.memory for item in evaluated if not item.origin.memory.fits_hbm), None)
    outcome = _record(solved["deployment_outcome"]) if solved is not None else None
    reason = (
        "stack_policy_shipping_ineligible" if gaps else "hbm_oom" if failed_memory is not None
        else f"target_replay_{replay_sla['metric'].removesuffix('_ms')}_sla" if replay_sla is not None and replay_sla_failed
        else _text((outcome or {}).get("limiting_constraint") or "infeasible")
    )
    feasible = not gaps and not replay_sla_failed and best is not None and (origin_fits or bool(pending_materialization))
    challengers = _shipping_challengers(solved, best) if feasible and solved is not None else []
    rec_dep: dict[str, JsonTree] = {
        "deployment_mode": dep_norm, "winner_mode": solved.get("winner_mode") if feasible and solved is not None else None,
        "feasible": feasible, "search_coverage": dict(search),
        "best_configuration": best if feasible else None,
        "best_pd": solved.get("best_pd") if feasible and solved is not None else None,
        "best_colocated": solved.get("best_colocated") if feasible and solved is not None else None,
        "runner_ups": challengers,
    }
    if outcome is not None and not feasible and best is not None:
        outcome = {**outcome, "status": "partial" if partial else "infeasible",
                   "has_winner_case": False, "limiting_constraint": reason}
    rec_dep["deployment_outcome"] = outcome
    coverage_fields: dict[str, JsonTree] = asdict(coverage)
    fleet_capacity = solved.get("fleet_weight_capacity") if solved is not None else None
    candidates = _records(solved.get("candidates")) if solved is not None else ()
    solution: dict[str, JsonTree] = {
        "schema": SOLVE_SCHEMA, "mode": solve_mode, "analysis_mode": solve_mode,
        "feature_track": track, "allow_unbound_formula": allow_unbound_formula,
        "deployment_mode": dep_norm, "deployment_outcome": outcome,
        "domain_outcome": "partial" if partial else "ok" if feasible else "infeasible",
        "model": model_id, "hardware": sku, "num_devices": num_devices, "scenario": scenario,
        "feasible": feasible, "recommended_deployment": rec_dep,
        "capacity_ledger": _memory_ledger(evaluated, best),
        "memory_capacity_receipts": {
            {"pd_prefill": "prefill", "pd_decode": "decode"}.get(item.role, item.role): plain_json_value(project_json(item.origin.memory))
            for item in evaluated
        },
        "coverage_receipt": coverage_fields, "four_track_waterfall": None, "bottleneck_roofline": None,
        "completed_candidates": coverage.completed_candidates, "unresolved_candidates": unresolved,
        "best_feasible_so_far": best, "pareto_frontier": frontier,
        "pending_winner_materialization": pending_materialization,
        "fleet_weight_capacity": fleet_capacity,
        "pd_pool_summary": solved.get("pd_pool_summary") if solved is not None else None,
        "capability_gaps": [row["capability_gap"] for row in candidates if row.get("capability_gap")],
        "repro_cmd": repro_cmd,
    }
    before_solved = None
    if target_track is not None:
        before_solved = (
            solved if compare_track == track and not target_envelope and rewrite_plan is None
            else search_deployment(track=compare_track)
        )
        before = _iso_sla_state(before_solved, compare_track)
        after = _iso_sla_state(solved, track, winner, normalize_json_object(replay_sla) if replay_sla is not None else None)
        comparison_reason: JsonTree
        if not feasible and not partial:
            status, comparison_reason = "infeasible", reason
            after.update(status=status, reason=reason)
        elif partial or before["status"] in {"partial", "budget_incomplete"}:
            status, comparison_reason = "partial", "SIM_BUDGET_EXHAUSTED"
        elif before["status"] != "feasible":
            status, comparison_reason = "infeasible", before["reason"]
        else:
            status, comparison_reason = "compared", None
        solution["iso_sla_comparison"] = {
            "status": status, "reason": comparison_reason, "track": track,
            "mode": solve_mode, "allow_unbound_formula": allow_unbound_formula,
            "before": before, "after": after,
        }
        if target_envelope and output > 1 and dep_norm != "pd_prefill":
            # The sweep sizes decode on the composed case. Its SLA values and
            # goodput do not measure the representative rewrite replay.
            after["decode_sizing_basis"] = "composed_track_sla_ramp"
        if rewrite_at_winner:
            after["prefill_sizing_basis"] = "composed_track_prefill_replay"
    elif feasible and not pending_materialization:
        solution["iso_sla_comparison"] = (
            {"status": "single_plan", "reason": "shipping_deployment_evaluated", "track": track}
            if solve_mode == "simulation"
            else {"status": "unavailable", "reason": "target_deployment_not_requested", "track": track}
        )
    if partial:
        solution["error_code"] = "SIM_BUDGET_EXHAUSTED"
        if not feasible or pending_materialization:
            return solution
    if not feasible:
        rec_dep["infeasible_summary"] = _infeasible_candidate_summary(solved or {})
        oom = "hbm" in reason or "oom" in reason
        solution["sla_dimensions"] = (outcome or {}).get("sla_dimensions", [])
        solution["error_code"] = (
            "SIM_CAPABILITY_GAP_V021" if gaps else "SIM_INFEASIBLE_HBM_OOM" if oom
            else "SIM_INFEASIBLE_SLA" if "sla" in reason else "SIM_NO_ADMISSIBLE_PLACEMENT"
        )
        tried = tuple(sorted({_integer(row["used_dies"]) for row in candidates if row.get("used_dies")}))
        required = usable = None
        floor = _record(fleet_capacity) if fleet_capacity is not None else None
        min_required = _integer(floor["min_required_dies_lower_bound"]) if floor is not None else None
        if oom and reason == "fleet_checkpoint_hbm_oom" and floor is not None:
            required = _integer(floor["single_copy_required_bytes"]) * _integer(floor["role_copies"])
            usable = _integer(floor["usable_hbm_bytes_per_die"]) * num_devices
            argv[argv.index("--num-devices") + 1] = str(min_required)
        elif oom and failed_memory is None:
            witness = next((row["rank_capacity_failure"] for row in candidates if row.get("rank_capacity_failure")), None)
            if witness is not None:
                witness_record = _record(witness)
                required, usable = _integer(witness_record["required_bytes"]), _integer(witness_record["usable_bytes"])
        elif failed_memory is not None:
            required = max(failed_memory.total_used_bytes, failed_memory.load_peak_hbm_bytes)
            usable = failed_memory.usable_hbm_budget_bytes
        solution["infeasible_receipt"] = plain_json_value(project_json(InfeasibleDiagnosticReceipt(
            reason, tried,
            Slot.of(required / BYTES_PER_GIB) if required is not None else EMPTY_SLOT,
            Slot.of(usable / BYTES_PER_GIB) if usable is not None else EMPTY_SLOT,
            EMPTY_SLOT, shlex.join(argv), EMPTY_SLOT if min_required is None else Slot.of(min_required),
            Slot.of(_text(basis)) if floor is not None and (basis := floor["lower_bound_basis"]) is not None else EMPTY_SLOT,
        )))
        if gaps:
            gap_fields: list[dict[str, JsonTree]] = []
            for gap in gaps:
                gap_record: dict[str, JsonTree] = asdict(gap)
                gap_fields.append(gap_record)
            solution["capability_gaps"] = gap_fields
        return solution
    assert solved is not None and best is not None
    receipt, bindings = _serving_plan(evaluated, best, challengers, coverage, repro_cmd, num_devices)
    serving_plan = plain_json_object(wire_mapping(project_json(receipt), "deployment_serving_plan"))
    solution["serving_plan"] = serving_plan
    # The bundle codec accepts colocated deployments and complete PD pairs.
    if dep_norm in {"pd_prefill", "pd_decode"}:
        if bindings:
            binding_fields: dict[str, JsonTree] = asdict(bindings[0])
            rec_dep["standalone_deployment_binding"] = binding_fields
    else:
        all_binding_fields: list[dict[str, JsonTree]] = []
        for binding in bindings:
            replay_row: dict[str, JsonTree] = asdict(binding)
            all_binding_fields.append(replay_row)
        solution["resolved_deployment_bindings"] = all_binding_fields
    winner = evaluated[-1]
    solution["native_execution_readiness"] = _native_execution_readiness()
    solution["sla_dimensions"] = best.get("sla_dimensions", [])
    solution["evaluated_feasible_dies"] = best["used_dies"]
    floor = _record(fleet_capacity) if fleet_capacity is not None else None
    if floor is not None and floor["min_required_dies_lower_bound"] == best["used_dies"]:
        solution["min_feasible_dies"] = best["used_dies"]
    solution["serving_output_tps_per_die"] = best.get("serving_output_tps_per_die")
    solution["input_tps"] = best.get("input_tps")
    solution["bottleneck_roofline"] = _origin_roofline(winner)
    if (
        (efficiency_analyzer is not None or winner_efficiency_projector is not None)
        and efficiency_options is not None
        and budget.can_spend_eval()
    ):
        try:
            efficiency = _winner_efficiency_4d(
                evaluated, efficiency_options, primitive_table, prompt, efficiency_analyzer,
                winner_efficiency_projector,
            )
        except TimeoutError as exc:
            if deadline is None or not deadline.is_expired():
                raise
            record_degraded("SIM_OPTIONAL_ANALYSIS_DEADLINE", type(exc).__name__, component="sim.solve")
    if efficiency is not None:
        solution["efficiency_4d"] = efficiency
    if (ablate_prs or export_requested) and not pending_materialization:
        export_plan: dict[str, JsonTree] = {**serving_plan}
        if winner.role == "colocated" and output == 1:
            # The workbook declares a physical step. Deployment SLA verdicts and
            # the sweep's capacity search belong to the deployment result.
            kpis = _record(export_plan["kpi_receipt"])
            export_plan = {**export_plan, "kpi_receipt": {
                key: kpis[key] for key in (
                    "step_span_ns", "idle_or_wait_ns", "step_conservation_err_ns", "allocated_dies", "used_dies",
                    "exposed_cube_ns", "exposed_vector_ns", "exposed_hbm_ns", "exposed_comm_ns",
                    "exposed_aicpu_ns", "exposed_host_bubble_ns",
                    "goodput_cluster_tps", "goodput_tps_per_allocated_die", "input_tps",
                    "serving_output_tps_per_die", "serving_window_ns",
                )
            }}
        export_solved: dict[str, _ExportValue] = {
            **solved, "step_request": winner.request, "serving_plan": export_plan,
        }
        if export_requested:
            assert winner.plan is not None
            export_solved["export_bundle"] = (winner.origin, winner.plan)
            export_solved["export_case"] = winner.case
        try:
            before_export = export_solved
            after_export: _ExportSource | None = None
            if (xlsx_path is not None and before_solved is not None
                    and before_solved["feasible"] and budget.can_spend_eval()):
                role, raw_case = _winner_role_cases(before_solved)[-1]
                first_rank = _integer(_record(before_solved["best_configuration"]).get("prefill_used_dies") or 0) if role == "pd_decode" else 0
                try:
                    baseline = _evaluated_role(
                        raw_case, before_solved, role=role, first_rank=first_rank, prompt=prompt, output=output,
                        primitive_table=primitive_table, runtime_binding=launch_runtime_binding,
                        track=compare_track, retain_plan=True, admission_mode=shared_kw["admission_mode"],
                    )
                except StackPolicyUnshippable as exc:
                    record_degraded("SIM_BASELINE_EXPORT_UNSHIPPABLE", str(exc), component="sim.solve")
                else:
                    assert baseline.plan is not None
                    before_export = {
                        **before_solved, "export_bundle": (baseline.origin, baseline.plan), "step_request": baseline.request,
                        "export_case": baseline.case,
                    }
                    after_export = export_solved
            waterfall, exports = _evaluate_winner_analysis(
                solved=solved, before_solved=before_export, after_solved=after_export, model=model, hardware=hardware,
                runtime_stack=shared_kw["runtime_stack"], prompt=prompt, output=output,
                ttft_slo_ms=shared_kw["ttft_sla_ms"], tpot_slo_ms=shared_kw["tpot_sla_ms"],
                layers=shared_kw["layers"], quant=shared_kw["quant"], kv_cache_dtype=shared_kw["kv_cache_dtype"],
                indexer_kv_dtype=shared_kw["indexer_kv_dtype"], topology_preset=shared_kw["topology_preset"],
                ranks_per_node=shared_kw["ranks_per_node"], mtp_accept=shared_kw["mtp_acceptance_length"],
                ablate_prs=ablate_prs, artifact_writer=artifact_writer, xlsx_path=xlsx_path, trace_path=trace_path,
                compare_track=compare_track, target_track=track, mode=solve_mode, rewrite_plan=rewrite_plan,
                winner=winner,
            )
        except TimeoutError as exc:
            if deadline is None or not deadline.is_expired():
                raise
            if not export_requested:
                record_degraded("SIM_OPTIONAL_ANALYSIS_DEADLINE", type(exc).__name__, component="sim.solve")
                return solution
            record_degraded("SIM_BUDGET_EXHAUSTED", type(exc).__name__, component="sim.solve")
            solution.update(domain_outcome="partial", error_code="SIM_BUDGET_EXHAUSTED",
                            publication_status="deadline_exceeded")
            return solution
        if export_requested and deadline is not None and deadline.is_expired():
            solution.update(domain_outcome="partial", error_code="SIM_BUDGET_EXHAUSTED",
                            publication_status="completed_after_deadline")
        solution["four_track_waterfall"] = waterfall
        if exports is not None:
            solution["exports"] = (
                {**exports, "replay_basis": "canonical_hub_winner"} if winner.target_replay is not None else exports
            )
    return solution


def _origin_roofline(winner: _EvaluatedRole) -> dict[str, JsonTree]:
    summary = winner.origin.summary
    request = winner.request
    lead_families: dict[tuple[str, str], list[EvaluatedKernelReceipt]] = defaultdict(list)
    exposed_by_family: dict[tuple[str, str], float] = defaultdict(float)
    for kernel in winner.origin.kernels:
        key = kernel.family, kernel.implementation_id or kernel.aclnn_symbol
        exposed_by_family[key] += kernel.exposed_us
        if kernel.occurrence_key[0] == 0:
            lead_families[key].append(kernel)
    durations = {key: sum(row.duration_us for row in lead_families[key]) for key in exposed_by_family}
    top_families: list[dict[str, JsonTree]] = []
    # Include every family so the rows account for the full exposed device time.
    def family_order(key: tuple[str, str]) -> tuple[float, tuple[str, str]]:
        return -durations[key], key

    for key in sorted(durations, key=family_order):
        duration = durations[key]
        rows = lead_families[key]
        denominator = duration or 1.0
        top_families.append({
            "family": key[0], "recipe": key[1], "duration_ms": duration / US_PER_MS,
            "exposed_ms": exposed_by_family[key] / US_PER_MS,
            "share_of_step": duration / summary.step_span_us if summary.step_span_us else 0.0,
            "cube_mfu": round(sum(row.mfu * row.duration_us for row in rows) / denominator, RATIO_DIGITS),
            "vec_mfu": round(sum(row.vec_mfu * row.duration_us for row in rows) / denominator, RATIO_DIGITS),
            "mbu": round(sum(row.mbu * row.duration_us for row in rows) / denominator, RATIO_DIGITS),
            "link_util": round(sum(row.link_util * row.duration_us for row in rows) / denominator, RATIO_DIGITS),
        })
    return {
        "geometry": {"phase": request.phase, "scope": request.scope, "tokens": request.tokens,
                     "context": request.context, "sequences": request.sequences},
        "step_ms": summary.step_span_us / US_PER_MS,
        "roofline": {"cube_mfu": summary.mfu, "vec_mfu": summary.vec_mfu, "mbu": summary.mbu,
                     "link_util": summary.link_util, "cv_overlap": None,
                     "roofline_efficiency": summary.l_star_step_us / summary.step_span_us if summary.step_span_us else None},
        "top_families": top_families,
    }


def _winner_efficiency_4d(
    evaluated: Sequence[_EvaluatedRole], options: _Record, primitive_table: PrimitiveTable | None, prompt: int,
    analyze_efficiency_4d: EfficiencyAnalyzer | None, project_origin: _EfficiencyProjector | None,
) -> _Record:
    match options["phase"]:
        case "prefill" | "decode" | "denoise_step" | "text_encode" | "vae_decode" | "vision_encode" as phase:
            pass
        case invalid:
            raise ModelingError(f"invalid_efficiency_phase:{invalid}")
    winner = next((item for item in evaluated if item.request.phase == phase), evaluated[-1])
    request = winner.request
    defaults: dict[str, JsonTree] = {
        "phase": phase, "scope": request.scope, "sequences": request.sequences,
        "tokens": request.tokens, "context": request.context,
    }
    if request.phase != phase:
        defaults.update(tokens=prompt if phase == "prefill" else 1,
                        context=0 if phase == "prefill" else prompt, sequences=1)
    elif project_origin is not None and all(defaults.get(name) == value for name, value in options.items()):
        return project_origin(winner.origin, request)
    if analyze_efficiency_4d is None:
        raise ModelingError("efficiency_override_requires_analyzer")
    geometry = {**defaults, **options}
    match geometry["scope"]:
        case "model" | "body" as scope:
            pass
        case invalid:
            raise ModelingError(f"invalid_efficiency_scope:{invalid}")
    count = geometry["sequences"]
    sequences = (tuple(_integer(item) for item in count)
                 if isinstance(count, Sequence) and not isinstance(count, str) else _integer(count))
    return analyze_efficiency_4d(
        parse_case(winner.case), primitive_table=primitive_table, phase=phase, scope=scope,
        tokens=_integer(geometry["tokens"]), context=_integer(geometry["context"]), sequences=sequences,
    )


__all__ = ["SOLVE_SCHEMA", "VALID_SOLVE_MODES", "solve_deployment"]


def _resolve_prefill_tokens_and_context(
    solved: Mapping[str, JsonTree],
    parsed_case: Case,
    prompt_tokens: int,
) -> tuple[int, int]:
    """Return evaluated ``(query_tokens, context_tokens)`` honoring persisted pooled prefix hits."""
    for source in (solved.get("best_configuration"), solved.get("pd_pool_summary"), solved):
        if not isinstance(source, Mapping):
            continue
        raw_q = source.get("effective_prefill_tokens")
        raw_ctx = source.get("prefix_hit_tokens")
        if raw_q is not None:
            q_tok = max(1, _integer(raw_q))
            ctx_tok = max(0, _integer(raw_ctx or 0))
            return q_tok, ctx_tok
        if raw_ctx is not None:
            ctx_tok = max(0, min(_integer(raw_ctx), max(0, int(prompt_tokens) - 1)))
            return max(1, int(prompt_tokens) - ctx_tok), ctx_tok
    return _prefill_prefix_split(parsed_case, int(prompt_tokens))
