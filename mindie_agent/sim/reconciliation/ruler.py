# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only reconciliation of one explicitly scoped profiler capture."""

from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median_high
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.ir.types import AccuracyTier
from mindie_agent.sim.catalog.subgraph_obligations import (
    project_frozen_subgraph_demand,
    project_subgraph_demand,
)
from mindie_agent.sim.ir import OccurrenceKey
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.hub_contracts import LeafFamilyRegistry
from mindie_agent.sim.ir.logical_graph import logical_boundary_sha256
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    ReceiptScope,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.bench_matrix import (
    BenchJson,
    CampaignCaseRecord,
    CampaignManifest,
    HardwareNominalSpec,
)
from mindie_agent.sim.schema.json_wire import JsonObject
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest

from .campaign_integrity import (
    _load_bounded_json,
    nominal_spec_for_sku,
    verify_campaign_integrity,
    verify_clock_in_band,
)
from .contracts import (
    CampaignIntegrityError,
    CapturePair,
    ClockSample,
    DvfsEstimate,
    ExecutionSlice,
    ObservedKernel,
    ProfilerCapture,
    ReconciliationReport,
    StepSelection,
    TimingBasis,
)

if TYPE_CHECKING:
    from mindie_agent.sim.observations.captures import CaptureCaseMetadata


INLINE_LEDGER_BUDGET_BYTES = 25_000_000
ClockReplay = Callable[[PhysicalKernelPlan, DvfsEstimate], tuple[PhysicalKernelPlan, EvaluatedOriginReceipt]]


def observed_clock_replay(
    case: Case, primitive_table: PrimitiveTable | None, scope: ReceiptScope,
    *, leaf_registry: LeafFamilyRegistry | None = None,
) -> ClockReplay:
    """Reevaluate the same physical plan at the capture's measured clock."""
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    def replay(plan: PhysicalKernelPlan, estimate: DvfsEstimate) -> tuple[PhysicalKernelPlan, EvaluatedOriginReceipt]:
        base = plan.hardware_env
        hardware = resolve_hardware_env(
            case.machine, usable_hbm_ratio=base.usable_hbm_ratio, mode=base.primitive_binding.mode,
            primitive_table=Slot.of(primitive_table) if primitive_table is not None else Slot(),
            runtime_env=base.runtime_env,
            observed_aicore_freq_mhz=Slot.of(median_high(sample.mhz for sample in estimate.intervals)),
        )
        replayed = replace(plan, hardware_env=hardware)
        return replayed, CanonicalOriginSpine(
            case, primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT, leaf_registry=Slot.of(leaf_registry) if leaf_registry is not None else EMPTY_SLOT,
        ).evaluate(replayed, scope)

    return replay


def reconciliation_plan(plan: PhysicalKernelPlan, rank: int) -> PhysicalKernelPlan:
    """Keep the first pipeline stage and its peers for a capture of that stage."""
    captured = next((ops for index, ops in reversed(plan.kernels_by_rank) if index == rank), ())
    if not captured or any(op.occurrence_key[1] != 0 for op in captured):
        return plan
    first_stage = tuple((key, ops) for key, ops in plan.kernels_by_rank
                        if ops and all(op.occurrence_key[1] == 0 for op in ops))
    if len(first_stage) == len(plan.kernels_by_rank):
        return plan
    stage_ranks = {key for key, _ in first_stage}
    remaining_ranks = dict(plan.kernels_by_rank).keys() - stage_ranks
    stage_ops = {(op.occurrence_key[0], op.occurrence_key[3]) for _, ops in first_stage for op in ops}
    excluded_ops = {(op.occurrence_key[0], op.occurrence_key[3])
                    for key, ops in plan.kernels_by_rank if key in remaining_ranks for op in ops} - stage_ops
    if any(
        (op.hccl_group.present and op.family != "pp_p2p" and remaining_ranks.intersection(op.hccl_group.value.ranks))
        or any((op.occurrence_key[0], dep) in excluded_ops for dep in (*op.data_deps, *op.control_deps))
        for _, ops in first_stage for op in ops
    ):
        return plan
    envelope = plan.execution_envelope
    demand = project_subgraph_demand(plan.subgraph_demand, plan.kernels_by_rank, first_stage)
    excluded_owners = {
        (replica, stage, die) for rank, kernels in plan.kernels_by_rank if rank in remaining_ranks
        for kernel in kernels for replica, stage, die, _ in (kernel.occurrence_key,)
    }
    if plan.pre_contraction_demand.present:
        excluded_owners.update(
            (entry.replica, entry.pp_stage, entry.die) for entry in plan.pre_contraction_demand.value.entries
            if entry.pp_stage != 0 or entry.die in remaining_ranks
        )
    frozen = project_frozen_subgraph_demand(
        plan.pre_contraction_demand, plan.kernels_by_rank, first_stage, exclude_owners=frozenset(excluded_owners),
    )
    graph_sha = plan.logical_graph_sha256
    if envelope.present:
        handoffs = {(op.occurrence_key[0], dep)
                    for key, ops in plan.kernels_by_rank if key in remaining_ranks
                    for op in ops for dep in (*op.data_deps, *op.control_deps)} & stage_ops
        roots = tuple(sorted(set(envelope.value.logical_roots) | handoffs))
        payload = canonical_sha256((graph_sha, tuple(sorted(stage_ranks))))
        graph_sha = logical_boundary_sha256(payload, roots)
        scoped = replace(envelope.value, logical_roots=roots, logical_graph_payload_sha256=payload,
                         subgraph_demand_sha256=demand.value.ledger_sha256 if demand.present else "",
                         pre_contraction_demand_sha256=frozen.value.ledger_sha256 if frozen.present else "")
        envelope = Slot.of(scoped.with_port_bindings(graph_sha, tuple(
            item for item in envelope.value.admitted_occurrences if item[0] in stage_ranks
        )))
    return replace(
        plan, logical_graph_sha256=graph_sha, kernels_by_rank=first_stage, execution_envelope=envelope,
        subgraph_demand=demand, pre_contraction_demand=frozen,
        structural_aliases=tuple(
            item for item in plan.structural_aliases if item.occurrence[2] in stage_ranks
        ),
    )


def _case_request_to_compiled_step(case: Case, request: StepRequest) -> tuple[PhysicalKernelPlan, PrimitiveTable | None, Case]:
    """Bridge ``(Case, StepRequest)`` through clean-sheet ``sim.spec`` -> ``sim.resolve`` -> ``sim.frontend``."""
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.frontend import compile_logical_step
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import (
        UNSET,
        DecodeRequest,
        DenoiseRequest,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        PrefillRequest,
        RuntimeEnv,
        SimulationSpec,
        StepWorkloadRequest,
        WorkloadSpec,
    )
    from mindie_agent.sim.spec.types import AdmissionTier, GraphCaptureMode

    par = case.runtime.parallel
    dcp = par.dcp if par.dcp > 1 else par.cp
    num_devices = max(1, len(case.machine.dies))
    sku = case.machine.sku or case.machine.name
    quant_val = case.model.quant.value.name if case.model.quant.present and case.model.quant.value.name else UNSET
    kv_dt = case.model.quant.value.kv_dtype if case.model.quant.present and case.model.quant.value.kv_dtype else UNSET
    raw_cap = case.runtime.graph_capture_mode
    cap_mode: GraphCaptureMode | None = (
        "eager" if case.runtime.stack_context.raw_eager or raw_cap == "none"
        else "piecewise" if raw_cap == "piecewise"
        else "full_and_piecewise" if raw_cap == "full_and_piecewise"
        else "full" if raw_cap == "full"
        else None
    )
    is_cert = (
        request.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
        and case.runtime.admission.stage_e_admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
    )
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"
    seqs = (
        len(request.requests) if request.requests
        else (request.sequences if isinstance(request.sequences, int) else sum(request.sequences))
    )
    bs = max(1, seqs)
    req_tokens = max((v.q_len for v in request.requests), default=request.tokens)
    req_ctx = max((v.context for v in request.requests), default=request.context)
    prompt_len = max(1, req_tokens if request.phase == "prefill" else req_ctx)
    spec = SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=dcp,
            sp=True if "sequence_parallel" in case.runtime.kernels else UNSET,
            pp_layer_partition=case.runtime.pp_layer_partition.value if case.runtime.pp_layer_partition.present else UNSET,
        ),
        env=RuntimeEnv(stack=case.runtime.stack_impl if case.runtime.stack_impl else UNSET),
        opt=OptimizationSpec(
            quant=quant_val,
            kv_cache_dtype=kv_dt,
            graph_capture=cap_mode if cap_mode is not None else UNSET,
            multistream_shared_expert=case.runtime.multistream_overlap_shared_expert,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_len,
            concurrency=bs,
            max_num_seqs=max(bs, case.runtime.max_num_seqs),
            max_num_batched_tokens=max(prompt_len * bs, case.runtime.max_num_batched_tokens),
            max_model_len=max(prompt_len + req_tokens + 16, case.runtime.max_model_len),
        ),
        expert=ExpertOverrides(
            layers=case.model.layers,
            n_routed_experts=case.model.num_experts if case.model.num_experts > 0 else UNSET,
            num_experts_per_tok=case.model.top_k if case.model.top_k > 0 else UNSET,
        ),
        admission_tier=tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=is_cert)
    workload_req: StepWorkloadRequest
    if request.phase == "prefill":
        workload_req = PrefillRequest(bs=bs, prompt_len=max(1, req_tokens), prefix_len=max(0, req_ctx))
    elif request.phase == "denoise_step":
        workload_req = DenoiseRequest(bs=bs, latent_tokens=max(1, req_tokens))
    else:
        workload_req = DecodeRequest(bs=bs, ctx=max(1, req_ctx))
    step = resolve_step(scenario, workload_req)
    compiled = compile_logical_step(step)
    return compiled.physical_plan, compiled.build_result.bridge.primitive_table, compiled.build_result.bridge.case


def compile_reconciliation_step(
    case: Case, request: StepRequest, capture: ProfilerCapture,
) -> tuple[PhysicalKernelPlan, EvaluatedOriginReceipt, ClockReplay]:
    """Compile the nominal plan from case and request under INV-OBS-INVARIANCE."""
    from .projection import _project_hardware

    compiled_plan, table, bridged_case = _case_request_to_compiled_step(case, request)
    plan = reconciliation_plan(compiled_plan, capture.rank)
    replay = observed_clock_replay(bridged_case, table, request.scope)
    hw = _project_hardware(plan.hardware_env)
    baseline = DvfsEstimate(
        "nominal_fallback", hw.nominal_clock_mhz, hw.calibration_clock_mhz,
        (ClockSample(0, hw.nominal_clock_mhz),), "nominal counterfactual",
    )
    nominal_plan, receipt = replay(plan, baseline)
    return nominal_plan, receipt, replay


@dataclass(frozen=True, slots=True)
class CaptureCaseEvaluation:
    """Rank-local device evidence and its optional canonical reconciliation."""

    case_id: str
    selection: StepSelection | None = None
    capture_sha256: str | None = None
    rank: int | None = None
    report: ReconciliationReport | None = None
    reason: str | None = None
    timing_basis: TimingBasis = "steady_device_window"


@dataclass(frozen=True, slots=True)
class CaptureRescore:
    cases: tuple[CaptureCaseMetadata, ...]
    device_observations: tuple[CaptureCaseEvaluation, ...]
    device_case_links: tuple[tuple[str, str], ...]


class CaptureStepEvaluation(Protocol):
    @property
    def primitive_table(self) -> Slot[PrimitiveTable]: ...

    @property
    def evaluated_origin(self) -> EvaluatedOriginReceipt: ...

    @property
    def physical_plan(self) -> PhysicalKernelPlan: ...


CaptureOption = bool | int | float | str | tuple[int, ...]


class CapturePredictionApi(Protocol):
    """The public prediction surface supplied by a caller above reconciliation."""

    def compose_case(self, model: str, hardware: str, *, options: Mapping[str, CaptureOption]) -> Case: ...

    def evaluate_step(self, case: Case, request: StepRequest, /) -> CaptureStepEvaluation: ...



DvfsReplayMode = Literal["auto", "piecewise", "scalar_callback"]


class ReconciliationRuntime(Protocol):
    """Profiler services supplied by the integration entry point."""

    def read_kernel_details(
        self, path: Path, *, rank_csvs: Sequence[Path] | None = None,
    ) -> tuple[ObservedKernel, ...]: ...

    def align_for_origin(
        self, predicted: tuple[EvaluatedKernelReceipt, ...],
        physical: Mapping[OccurrenceKey, PhysicalKernelOp], observed: tuple[ObservedKernel, ...],
        regions: Mapping[OccurrenceKey, str | None],
    ) -> dict[int, int]: ...

    def reconcile_case_from_cli_args(self, args: Namespace) -> JsonObject: ...

    def select_steady_decode_step(
        self,
        capture: ProfilerCapture, *, expected_layers: int | None = None, phase: str = "decode",
        expected_batch_size: int | None = None, declared_mode: str | None = None,
        execution_slice: ExecutionSlice | None = None, output_tokens: int | None = None,
    ) -> StepSelection: ...

    def reconcile_four_layer(
        self,
        receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, capture: ProfilerCapture, *,
        scope: ReceiptScope, subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...],
        paired_captures: CapturePair | None = None,
        replay_at_clock: ClockReplay | None = None,
        accuracy_tier: AccuracyTier = "tier2_in_domain_step_6pct",
        ranking_cohort_us: Sequence[tuple[float, float]] = (),
        ledger_directory: Path | None = None,
        ledger_inline_budget_bytes: int = INLINE_LEDGER_BUDGET_BYTES,
        step_selection: StepSelection | None = None,
        dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
    ) -> ReconciliationReport: ...

    def evaluate_capture_case(
        self,
        metadata: CaptureCaseMetadata, *, prediction_api: CapturePredictionApi | None = None,
        fit_capture_uris: tuple[str, ...] = (),
        dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
    ) -> CaptureCaseEvaluation: ...

    def score_capture_cases(
        self,
        cases: Sequence[CaptureCaseMetadata], *, out: Path | str | None = None, workers: int = 1,
        prediction_api: CapturePredictionApi | None = None, fit_capture_uris: tuple[str, ...] = (),
        dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
    ) -> CaptureRescore: ...

_reconciliation_runtime: ReconciliationRuntime | None = None


def register_reconciliation_runtime(runtime: ReconciliationRuntime) -> None:
    """Bind the shared engine at the integration entry point."""
    global _reconciliation_runtime
    _reconciliation_runtime = runtime


@contextmanager
def use_reconciliation_runtime(runtime: ReconciliationRuntime | None) -> Iterator[None]:
    """Bind a runtime for the duration of the context and restore the prior binding."""
    global _reconciliation_runtime
    previous = _reconciliation_runtime
    _reconciliation_runtime = runtime
    try:
        yield
    finally:
        _reconciliation_runtime = previous


def require_reconciliation_runtime() -> ReconciliationRuntime:
    """Return the registered engine or reject an unbound call."""
    if _reconciliation_runtime is None:
        raise RuntimeError(
            "reconciliation_runtime_not_registered: call "
            "mindie_agent.integrations.reconciliation_bridge.install_reconciliation_runtime()"
        )
    return _reconciliation_runtime


def select_steady_decode_step(
    capture: ProfilerCapture, *, expected_layers: int | None = None, phase: str = "decode",
    expected_batch_size: int | None = None, declared_mode: str | None = None,
    execution_slice: ExecutionSlice | None = None, output_tokens: int | None = None,
) -> StepSelection:
    """Select the lower median of a steady rank-local decode regime."""
    return require_reconciliation_runtime().select_steady_decode_step(
        capture,
        expected_layers=expected_layers,
        phase=phase,
        expected_batch_size=expected_batch_size,
        declared_mode=declared_mode,
        execution_slice=execution_slice,
        output_tokens=output_tokens,
    )


def reconcile_four_layer(
    receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, capture: ProfilerCapture, *,
    scope: ReceiptScope, subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...],
    paired_captures: CapturePair | None = None,
    replay_at_clock: ClockReplay | None = None,
    accuracy_tier: AccuracyTier = "tier2_in_domain_step_6pct",
    ranking_cohort_us: Sequence[tuple[float, float]] = (),
    ledger_directory: Path | None = None,
    ledger_inline_budget_bytes: int = INLINE_LEDGER_BUDGET_BYTES,
    step_selection: StepSelection | None = None,
    dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
) -> ReconciliationReport:
    """Compare a step receipt and its plan to an equivalently bounded capture on one rank."""
    return require_reconciliation_runtime().reconcile_four_layer(
        receipt, plan, capture,
        scope=scope,
        subgraph_ids=subgraph_ids,
        fit_capture_uris=fit_capture_uris,
        paired_captures=paired_captures,
        replay_at_clock=replay_at_clock,
        accuracy_tier=accuracy_tier,
        ranking_cohort_us=ranking_cohort_us,
        ledger_directory=ledger_directory,
        ledger_inline_budget_bytes=ledger_inline_budget_bytes,
        step_selection=step_selection,
        dvfs_replay_mode=dvfs_replay_mode,
    )


def evaluate_capture_case(
    metadata: CaptureCaseMetadata, *, prediction_api: CapturePredictionApi | None = None,
    fit_capture_uris: tuple[str, ...] = (),
    dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
) -> CaptureCaseEvaluation:
    """Select the observed device step before evaluating the prediction."""
    return require_reconciliation_runtime().evaluate_capture_case(
        metadata,
        prediction_api=prediction_api,
        fit_capture_uris=fit_capture_uris,
        dvfs_replay_mode=dvfs_replay_mode,
    )


def score_capture_cases(
    cases: Sequence[CaptureCaseMetadata], *, out: Path | str | None = None, workers: int = 1,
    prediction_api: CapturePredictionApi | None = None, fit_capture_uris: tuple[str, ...] = (),
    dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
) -> CaptureRescore:
    """Reconcile each device capture once and retain the separate HTTP case records."""
    return require_reconciliation_runtime().score_capture_cases(
        cases,
        out=out,
        workers=workers,
        prediction_api=prediction_api,
        fit_capture_uris=fit_capture_uris,
        dvfs_replay_mode=dvfs_replay_mode,
    )


def rescore_capture_cases(
    cases: Sequence[CaptureCaseMetadata], *, out: Path | str | None = None, workers: int = 1,
    prediction_api: CapturePredictionApi | None = None, fit_capture_uris: tuple[str, ...] = (),
    dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
) -> CaptureRescore:
    """Reconcile each device capture once and retain the separate HTTP case records."""
    return score_capture_cases(
        cases,
        out=out,
        workers=workers,
        prediction_api=prediction_api,
        fit_capture_uris=fit_capture_uris,
        dvfs_replay_mode=dvfs_replay_mode,
    )


CLOCK_MATCH_REL_TOL = 1e-3

P99_ORDER_EPS = 1e-9

PCT_SCALE = 100.0

ROUND_APE_DIGITS = 4

MIN_POSITIVE = 0.0

DEFAULT_TIMED_NODES: tuple[str, ...] = ("n0",)

@dataclass(frozen=True, slots=True)
class CasePredictionReference:
    """Independent ``PredictionSpine`` + ``L*`` binding for one campaign case."""

    case_id: str
    pred_us: float
    l_star_us: float
    timed_nodes: tuple[str, ...]
    participating_ranks: tuple[int, ...]
    clock_operator: str
    normalized_clock_mhz: float

def _check_case_clock_and_lstar_binding(
    case: CampaignCaseRecord,
    pred_ref: CasePredictionReference,
    sku: str,
    nominal_spec: HardwareNominalSpec,
) -> None:
    if str(pred_ref.case_id) != str(case.case_id):
        raise CampaignIntegrityError(
            f"l_star_binding_case_id_mismatch:pred={pred_ref.case_id}:obs={case.case_id}"
        )
    verify_clock_in_band(sku, case.observed_clock_mhz, nominal_spec=nominal_spec)
    verify_clock_in_band(sku, pred_ref.normalized_clock_mhz, nominal_spec=nominal_spec)
    if case.clock_operator == "busy_union" and not case.traced_interval_verified:
        raise CampaignIntegrityError(
            f"busy_union_requires_traced_intervals:{case.case_id}"
        )
    if tuple(pred_ref.timed_nodes) != tuple(case.timed_nodes):
        raise CampaignIntegrityError(
            f"l_star_binding_timed_nodes_mismatch:{case.case_id}:"
            f"pred={pred_ref.timed_nodes}:obs={case.timed_nodes}"
        )
    if tuple(pred_ref.participating_ranks) != tuple(case.participating_ranks):
        raise CampaignIntegrityError(
            f"l_star_binding_ranks_mismatch:{case.case_id}:"
            f"pred={pred_ref.participating_ranks}:obs={case.participating_ranks}"
        )
    if str(pred_ref.clock_operator) != str(case.clock_operator):
        raise CampaignIntegrityError(
            f"l_star_binding_clock_operator_mismatch:{case.case_id}:"
            f"pred={pred_ref.clock_operator}:obs={case.clock_operator}"
        )
    clk_err = abs(pred_ref.normalized_clock_mhz - case.observed_clock_mhz) / max(case.observed_clock_mhz, P99_ORDER_EPS)
    if not math.isfinite(clk_err) or clk_err > CLOCK_MATCH_REL_TOL:
        raise CampaignIntegrityError(
            f"l_star_binding_clock_mhz_mismatch:{case.case_id}:"
            f"pred={pred_ref.normalized_clock_mhz}:obs={case.observed_clock_mhz}"
        )

def verify_case_prediction_binding(
    case: CampaignCaseRecord,
    pred_ref: CasePredictionReference,
    sku: str,
    *,
    nominal_spec: HardwareNominalSpec | None = None,
) -> None:
    """Verify live prediction reference matches canonical case clock, ranks, and timed nodes."""
    spec = nominal_spec or nominal_spec_for_sku(sku)
    _check_case_clock_and_lstar_binding(case, pred_ref, sku, spec)

def bind_case_prediction_reference(
    case: CampaignCaseRecord,
    *,
    pred_us: float,
    l_star_us: float,
    timed_nodes: Sequence[str],
    participating_ranks: Sequence[int],
    clock_operator: str,
    normalized_clock_mhz: float,
    sku: str,
    nominal_spec: HardwareNominalSpec | None = None,
) -> CasePredictionReference:
    """Construct and fail-closed verify a live ``CasePredictionReference`` for ``case``."""
    pred_val = float(pred_us)
    lstar_val = float(l_star_us)
    if not math.isfinite(pred_val) or pred_val < MIN_POSITIVE:
        raise CampaignIntegrityError(f"l_star_binding_invalid_pred_us:{case.case_id}:{pred_us!r}")
    if not math.isfinite(lstar_val) or lstar_val < MIN_POSITIVE:
        raise CampaignIntegrityError(f"l_star_binding_invalid_l_star_us:{case.case_id}:{l_star_us!r}")
    ref = CasePredictionReference(
        case_id=case.case_id,
        pred_us=pred_val,
        l_star_us=lstar_val,
        timed_nodes=tuple(str(n) for n in timed_nodes),
        participating_ranks=tuple(int(r) for r in participating_ranks),
        clock_operator=str(clock_operator),
        normalized_clock_mhz=float(normalized_clock_mhz),
    )
    verify_case_prediction_binding(case, ref, sku, nominal_spec=nominal_spec)
    return ref

def _load_campaign_for_diff(
    source: CampaignManifest | Mapping[str, BenchJson] | str | Path,
    explicit_dir: Path | None,
) -> CampaignManifest:
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        return verify_campaign_integrity(_load_bounded_json(src_path), base_dir=explicit_dir or src_path.parent)
    raw = source.to_dict(include_seal=True) if isinstance(source, CampaignManifest) else source
    return verify_campaign_integrity(raw, base_dir=explicit_dir)

_CampaignDiffValue = str | int | float | bool | None | JsonNull | Sequence["_CampaignDiffValue"] | Mapping[str, "_CampaignDiffValue"]


def diff_campaigns(
    baseline: CampaignManifest | Mapping[str, BenchJson] | str | Path,
    candidate: CampaignManifest | Mapping[str, BenchJson] | str | Path,
    *,
    baseline_dir: Path | None = None,
    candidate_dir: Path | None = None,
) -> dict[str, _CampaignDiffValue]:
    """Compare two version-fingerprinted campaigns on identical qualified execution semantics."""
    base = _load_campaign_for_diff(baseline, baseline_dir)
    cand = _load_campaign_for_diff(candidate, candidate_dir)

    base_fp = base.version_fingerprint.to_dict()
    cand_fp = cand.version_fingerprint.to_dict()
    env_diff = {
        k: {"baseline": base_fp.get(k), "candidate": cand_fp.get(k)}
        for k in sorted(set(base_fp) | set(cand_fp))
        if base_fp.get(k) != cand_fp.get(k)
    }

    base_ok = [c for c in base.cases if c.status == "ok" and c.qualified]
    cand_ok = [c for c in cand.cases if c.status == "ok" and c.qualified]
    skipped_unqual_base = sorted(c.case_id for c in base.cases if c.status == "ok" and not c.qualified)
    skipped_unqual_cand = sorted(c.case_id for c in cand.cases if c.status == "ok" and not c.qualified)

    base_by_full = {(c.canonical_key_digest, c.capture_mode, c.residency, c.clock_operator): c for c in base_ok}
    cand_by_full = {(c.canonical_key_digest, c.capture_mode, c.residency, c.clock_operator): c for c in cand_ok}
    base_by_kern = {(c.canonical_key_digest, c.capture_mode, c.residency): c for c in base_ok}
    cand_by_kern = {(c.canonical_key_digest, c.capture_mode, c.residency): c for c in cand_ok}
    base_blocked = {str(b.get("canonical_key_digest", "")) for b in base.blocked_cases if b.get("canonical_key_digest")}
    cand_blocked = {str(b.get("canonical_key_digest", "")) for b in cand.blocked_cases if b.get("canonical_key_digest")}

    incompatible_clock_op: list[dict[str, _CampaignDiffValue]] = []
    for kkey in sorted(set(base_by_kern) & set(cand_by_kern)):
        bc, cc = base_by_kern[kkey], cand_by_kern[kkey]
        if bc.clock_operator != cc.clock_operator:
            incompatible_clock_op.append({
                "case_id": cc.case_id,
                "canonical_key_digest": cc.canonical_key_digest,
                "baseline_clock_operator": bc.clock_operator,
                "candidate_clock_operator": cc.clock_operator,
            })

    kernel_deltas: list[dict[str, _CampaignDiffValue]] = []
    clock_mismatch_cases: list[str] = []
    for key in sorted(set(base_by_full) & set(cand_by_full)):
        bc, cc = base_by_full[key], cand_by_full[key]
        clock_ratio = cc.observed_clock_mhz / bc.observed_clock_mhz
        clk_err = abs(cc.observed_clock_mhz - bc.observed_clock_mhz) / max(bc.observed_clock_mhz, P99_ORDER_EPS)
        clock_compatible = clk_err <= CLOCK_MATCH_REL_TOL
        delta_us = cc.p50_us - bc.p50_us
        if clock_compatible:
            delta_pct: float | None = round((delta_us / bc.p50_us) * PCT_SCALE, ROUND_APE_DIGITS)
            speedup: float | None = round(bc.p50_us / cc.p50_us, ROUND_APE_DIGITS)
        else:
            clock_mismatch_cases.append(cc.case_id)
            delta_pct = None
            speedup = None
        kernel_deltas.append({
            "case_id": cc.case_id,
            "canonical_key_digest": cc.canonical_key_digest,
            "capture_mode": cc.capture_mode,
            "residency": cc.residency,
            "clock_operator": cc.clock_operator,
            "upstream_abi": cc.upstream_abi or bc.upstream_abi,
            "baseline_p50_us": bc.p50_us,
            "candidate_p50_us": cc.p50_us,
            "baseline_clock_mhz": bc.observed_clock_mhz,
            "candidate_clock_mhz": cc.observed_clock_mhz,
            "clock_ratio": round(clock_ratio, ROUND_APE_DIGITS),
            "clock_compatible": clock_compatible,
            "delta_us": round(delta_us, ROUND_APE_DIGITS),
            "delta_pct": delta_pct,
            "speedup_ratio": speedup,
        })

    base_ok_digests = {c.canonical_key_digest for c in base_ok}
    cand_ok_digests = {c.canonical_key_digest for c in cand_ok}
    return {
        "schema": "mindie-sim.campaign-diff/1",
        "baseline_campaign_id": base.campaign_id,
        "candidate_campaign_id": cand.campaign_id,
        "baseline_env_fingerprint_id": base.env_fingerprint_id,
        "candidate_env_fingerprint_id": cand.env_fingerprint_id,
        "version_fingerprint_diff": env_diff,
        "matched_kernels": len(kernel_deltas),
        "incompatible_clock_operator_pairs": incompatible_clock_op,
        "clock_mismatch_cases": clock_mismatch_cases,
        "skipped_unqualified_baseline": skipped_unqual_base,
        "skipped_unqualified_candidate": skipped_unqual_cand,
        "newly_supported": sorted(cand_ok_digests & base_blocked),
        "newly_broken": sorted(base_ok_digests & cand_blocked),
        "kernel_deltas": kernel_deltas,
    }
