# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project simulator plans and captures into the profiler reconciliation engine."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from math import prod
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeVar, cast

from mindie_agent.contracts.diagnostic import OnboardingGapLedger
from mindie_agent.contracts.ir.types import AccuracyTier
from mindie_agent.contracts.reconciliation import (
    RECONCILIATION_REPORT_SCHEMA_V2,
    RECONCILIATION_REPORT_SCHEMA_V3,
    AccuracyGateSummary,
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedStepPlan,
    ObservedKernelRecord,
    ObservedNonKernelRecord,
    ObservedStepAccounting,
    ObservedStepSelection,
    OccurrenceKey,
    RaggedRowGeometryWitness,
    ReconciliationExecutionSlice,
    ReconciliationReport,
    ReconciliationScope,
    execution_slice_for_capture_mode,
)
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode
from mindie_agent.core.cli_kit import InputPayloadError
from mindie_agent.core.io import sha256_file

_Plan = TypeVar("_Plan")
_Item = TypeVar("_Item")
_Result = TypeVar("_Result")
_Compose = TypeVar("_Compose")
_Evaluate = TypeVar("_Evaluate")
DvfsReplayMode = Literal["auto", "piecewise", "scalar_callback"]


_ExpectedPlanClockReplay = Callable[[ExpectedStepPlan, DvfsEstimate], ExpectedStepPlan]
_INLINE_LEDGER_BUDGET_BYTES = 25_000_000
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _reject_diagnostic(*values: object) -> None:
    if any(isinstance(value, OnboardingGapLedger) or value == ProvenanceTier.DIAGNOSTIC_UNSEALED for value in values):
        raise ValueError("diagnostic_unsealed_execution_forbidden")


def _physical_expected_plan(
    receipt: object, plan: object, *, rank: int, scope: ReconciliationScope,
    subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...] = (),
    geometry: RaggedRowGeometryWitness | None = None,
) -> ExpectedStepPlan:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.reconciliation.projection import project_expected_step_plan

    _reject_diagnostic(receipt, plan)
    if not isinstance(receipt, EvaluatedOriginReceipt) or not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("reconciliation_receipt_or_plan_invalid")

    _reject_diagnostic(receipt.provenance_tier)
    if plan.execution_envelope.present:
        _reject_diagnostic(plan.execution_envelope.value.provenance_tier)
    expected = project_expected_step_plan(
        receipt, plan, rank=rank, scope=scope, subgraph_ids=subgraph_ids, fit_capture_uris=fit_capture_uris,
    )
    rank_ops = dict(plan.kernels_by_rank)[rank]
    streams = {op.occurrence_key: op.stream_id for op in rank_ops}
    vector_mfu = {row.occurrence_key: row.vec_mfu for row in receipt.kernels if 0 < row.vec_mfu <= 1}
    if geometry is not None:
        if not rank_ops:
            raise ValueError("ragged_row_missing_physical_rank")
        views = dict(plan.requests_by_replica).get(rank_ops[0].occurrence_key[0], ())
        requested = tuple(
            (owner, context, sum(geometry.valid_mask[lo:hi]), hi - lo)
            for owner, context, (lo, hi) in zip(geometry.row_owners, geometry.contexts, pairwise(geometry.offsets), strict=True)
            if owner is not None
        )
        realized = tuple(
            (view.request_id, view.context, view.verify_query_len, view.padded_q_len)
            for view in views if not view.padding
        )
        if realized != requested:
            raise ValueError("ragged_row_physical_request_mismatch")
        # Bind the extent at the backbone entry, before later sharding or draft launches change it.
        entry_op = next((op for op in rank_ops if op.family in {"embedding", "rmsnorm", "add_rmsnorm"}), None)
        launch_rows: int | None = None
        if entry_op is not None:
            if entry_op.family == "embedding":
                if len(entry_op.input_ports) == len(entry_op.inputs):
                    launch_rows = next((
                        tensor.physical_shape[0]
                        for port, tensor in zip(entry_op.input_ports, entry_op.inputs, strict=True)
                        if port.port_name == "token_ids" and tensor.physical_shape
                    ), None)
            elif entry_op.inputs and entry_op.inputs[0].physical_shape:
                launch_rows = entry_op.inputs[0].physical_shape[0]
        if launch_rows != len(geometry.valid_mask):
            raise ValueError("ragged_row_physical_padding_mismatch")
    return replace(expected, ragged_row_geometry=geometry, kernels=tuple(
        replace(
            row, stream_id=streams[row.occurrence_key], device_id=rank,
            clock_sensitive_ratio=vector_mfu.get(row.occurrence_key, row.clock_sensitive_ratio)
            if row.bound_type == "hbm" and row.core_type in {"AIV", "MIX"} else row.clock_sensitive_ratio,
        )
        for row in expected.kernels
    ))


def _project_clock_replay(
    plan: _Plan, replay: Callable[[_Plan, DvfsEstimate], tuple[_Plan, object]],
) -> _ExpectedPlanClockReplay:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan

    if not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("reconciliation_physical_plan_required")

    def replay_expected(expected: ExpectedStepPlan, estimate: DvfsEstimate) -> ExpectedStepPlan:
        replayed_plan, receipt = replay(plan, estimate)
        if not isinstance(replayed_plan, PhysicalKernelPlan) or not isinstance(receipt, EvaluatedOriginReceipt):
            raise TypeError("reconciliation_counterfactual_receipt_invalid")
        if (expected.physical_plan_sha256 != plan.physical_plan_sha256
                or replace(replayed_plan, hardware_env=plan.hardware_env) != plan
                or replayed_plan.hardware_env.canonical_sku != plan.hardware_env.canonical_sku
                or replayed_plan.physical_plan_sha256 != receipt.physical_plan_sha256
                or replayed_plan.hardware_env != receipt.hardware_env):
            raise ValueError("reconciliation_counterfactual_plan_mismatch")
        return _physical_expected_plan(
            receipt, replayed_plan, rank=expected.rank, scope=expected.scope,
            subgraph_ids=expected.subgraph_ids, fit_capture_uris=expected.fit_capture_uris,
            geometry=expected.ragged_row_geometry,
        )

    return replay_expected


def compile_expected_step_plan(
    case: object, request: object, capture: object, *,
    scope: ReconciliationScope, subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...] = (),
) -> tuple[ExpectedStepPlan, _ExpectedPlanClockReplay]:
    from mindie_agent.sim.reconciliation.contracts import ProfilerCapture
    from mindie_agent.sim.reconciliation.ruler import compile_reconciliation_step
    from mindie_agent.sim.schema.runtime_contracts import Case, reject_diagnostic_case
    from mindie_agent.sim.schema.step import StepRequest

    if not isinstance(case, Case) or not isinstance(request, StepRequest) or not isinstance(capture, ProfilerCapture):
        raise TypeError("reconciliation_case_request_or_capture_invalid")
    reject_diagnostic_case(case)
    plan, receipt, replay = compile_reconciliation_step(case, request, capture)
    expected = _physical_expected_plan(
        receipt, plan, rank=capture.rank, scope=scope, subgraph_ids=subgraph_ids, fit_capture_uris=fit_capture_uris,
    )
    return expected, _project_clock_replay(plan, replay)


def reconcile_sim_capture(
    receipt: object, plan: _Plan, capture: object, *,
    scope: ReconciliationScope, subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...] = (),
    paired_captures: object | None = None,
    replay_at_clock: Callable[[_Plan, DvfsEstimate], tuple[_Plan, object]] | None = None,
    dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
    accuracy_tier: AccuracyTier = "tier2_in_domain_step_6pct",
    ranking_cohort_us: Sequence[tuple[float, float]] = (),
    ledger_directory: Path | None = None,
    ledger_inline_budget_bytes: int = _INLINE_LEDGER_BUDGET_BYTES,
    step_selection: ObservedStepSelection | None = None,
    ragged_row_geometry: RaggedRowGeometryWitness | None = None,
    include_scorecard_3d: bool = True,
    schema_version: Literal["mindie-sim.reconciliation-report/2", "mindie-profiler.reconciliation-report/3"] = (
        RECONCILIATION_REPORT_SCHEMA_V3
    ),
) -> ReconciliationReport:
    from mindie_agent.profiler.reconcile.engine import reconcile_four_layer
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.reconciliation.contracts import CapturePair, ProfilerCapture
    from mindie_agent.sim.reconciliation.projection import (
        project_observed_capture_pair,
        project_observed_step_bundle,
    )

    _reject_diagnostic(receipt, plan, capture, paired_captures)
    original_plan = plan
    if not isinstance(receipt, EvaluatedOriginReceipt) or not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("reconciliation_receipt_or_plan_invalid")
    if not isinstance(capture, ProfilerCapture) or (
        paired_captures is not None and not isinstance(paired_captures, CapturePair)
    ):
        raise TypeError("reconciliation_capture_invalid")
    expected = _physical_expected_plan(
        receipt, plan, rank=capture.rank, scope=scope, subgraph_ids=subgraph_ids, fit_capture_uris=fit_capture_uris,
        geometry=ragged_row_geometry,
    )
    replay = _project_clock_replay(original_plan, replay_at_clock) if replay_at_clock is not None else None
    # Selection is a call argument so both projections of the same capture compare equal.
    observed = project_observed_step_bundle(capture)
    pair = project_observed_capture_pair(paired_captures) if paired_captures is not None else None
    return reconcile_four_layer(
        expected, observed, scope=scope, subgraph_ids=subgraph_ids, paired_captures=pair,
        replay_at_clock=replay, dvfs_replay_mode=dvfs_replay_mode, accuracy_tier=accuracy_tier,
        ranking_cohort_us=ranking_cohort_us, ledger_directory=ledger_directory,
        ledger_inline_budget_bytes=ledger_inline_budget_bytes, step_selection=step_selection,
        include_scorecard_3d=include_scorecard_3d, schema_version=schema_version,
    )


def _rank_step_geometry(
    records: object, rank: int, digest: str, selection: ObservedStepSelection,
) -> RaggedRowGeometryWitness | None:
    """Read geometry bound to the selected window of this rank's CSV."""
    if records is None:
        return None
    if not isinstance(records, list):
        raise ValueError("ragged_row_geometry_requires_array")
    witness = None
    for record in records:
        match record:
            case {"rank": int() as row_rank, "capture_sha256": str() as sha256, "step_index": int() as step}:
                if type(row_rank) is not int or type(step) is not int or row_rank < 0 or step < 0:
                    raise ValueError("ragged_row_invalid_window_binding")
                if (row_rank, sha256, step) != (rank, digest, selection.selected_step_index):
                    continue
            case _:
                raise ValueError("ragged_row_invalid_window_binding")

        match record:
            case {
                "live_request_ids": list() as ids, "live_batch": int() as live, "padded_batch": int() as padded,
                "capture_key": str() as key, "row_owners": list() as owners, "offsets": list() as offsets,
                "contexts": list() as contexts, "valid_mask": list() as mask, "live_widths": list() as widths,
                "padding": int() as padding,
            } if all(isinstance(item, str) for item in ids) and all(
                item is None or isinstance(item, str) for item in owners
            ):
                if witness is not None:
                    raise ValueError("ragged_row_ambiguous_window_binding")
                witness = RaggedRowGeometryWitness(
                    tuple(ids), live, padded, key, tuple(owners), tuple(offsets), tuple(contexts),
                    tuple(mask), tuple(widths), padding,
                )
            case _:
                raise ValueError("ragged_row_invalid_geometry")
    return witness


def _capture_row_geometry(
    selection: ObservedStepSelection, capture_mode: ReconciliationExecutionSlice,
) -> RaggedRowGeometryWitness:
    witness = selection.ragged_row_geometry
    if witness is None:
        raise ValueError("missing_profiled_row_geometry_evidence")
    if (witness.live_batch != selection.observed_batch_size
            or len(witness.valid_mask) != selection.observed_query_tokens
            or not witness.live_widths or min(witness.live_widths) <= 0):
        raise ValueError("ragged_row_observed_geometry_mismatch")
    for lo, hi in pairwise(witness.offsets):
        if any(witness.valid_mask[lo + sum(witness.valid_mask[lo:hi]):hi]):
            raise ValueError("ragged_row_nonprefix_mask_unmodeled")
    if capture_mode == "aclgraph_full_decode" and len(set(witness.live_widths)) != 1:
        raise ValueError("ragged_row_full_capture_requires_uniform_width")
    return witness


def _clock_samples(value: object) -> tuple[ClockIntervalSample, ...]:
    if not isinstance(value, (list, tuple)):
        raise InputPayloadError("clock_samples requires an array", error_code="INVALID_ARGUMENTS")
    samples = []
    for sample in value:
        if not isinstance(sample, dict):
            raise InputPayloadError("clock sample requires an object", error_code="INVALID_ARGUMENTS")
        start, mhz = sample.get("start_ns"), sample.get("mhz")
        if type(start) is not int or isinstance(mhz, bool) or not isinstance(mhz, (int, float)):
            raise InputPayloadError("clock sample requires start_ns and mhz", error_code="INVALID_ARGUMENTS")
        samples.append(ClockIntervalSample(start, mhz))
    return tuple(samples)


def _min_completion_length(value: object) -> int | None:
    if not isinstance(value, (list, tuple)) or not all(type(item) is int for item in value):
        raise InputPayloadError("completion_lengths requires integers", error_code="INVALID_ARGUMENTS")
    return min(value, default=None)


def read_kernel_details(
    path: Path, *, rank_csvs: Sequence[Path] | None = None,
) -> tuple[ObservedKernelRecord, ...]:
    from mindie_agent.profiler.reconcile.ingest import read_kernel_details as read_details

    return read_details(path, rank_csvs=rank_csvs)


def decode_accounting(row: Mapping[str, object]) -> ObservedStepAccounting:
    from mindie_agent.profiler.reconcile.ingest import decode_accounting as decode

    return decode(row)


@dataclass(frozen=True, slots=True)
class _PredictionFunctions(Generic[_Compose, _Evaluate]):
    compose_case: _Compose
    evaluate_step: _Evaluate


def _evaluate_in_worker(evaluate: Callable[[_Item], _Result], case: _Item) -> _Result:
    install_reconciliation_runtime()
    return evaluate(case)


def install_reconciliation_runtime() -> Callable[[Namespace], dict[str, object]]:
    """Bind the profiler engine to the simulator's reconciliation entry points."""
    from mindie_agent.sim.ir.origin_receipt import (
        AccuracyGateVerdict,
        EvaluatedKernelReceipt,
        EvaluatedOriginReceipt,
        NonKernelRecordLedger,
    )
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
    from mindie_agent.sim.observations.captures import CaptureCaseMetadata, CaptureProfile
    from mindie_agent.sim.reconciliation.contracts import CapturePair, ProfilerCapture
    from mindie_agent.sim.reconciliation.contracts import (
        ReconciliationReport as SimReconciliationReport,
    )
    from mindie_agent.sim.reconciliation.ruler import (
        CaptureCaseEvaluation,
        CaptureOption,
        CapturePredictionApi,
        CaptureRescore,
        ClockReplay,
        register_reconciliation_runtime,
    )
    from mindie_agent.sim.schema.json_wire import JsonObject, PlainJsonValue, normalize_json_object
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import ModelInput

    class _ComposeCaptureModel(Protocol):
        def __call__(self, model: ModelInput, hardware: str, *, options: Mapping[str, CaptureOption]) -> Case: ...

    def _load_capture(args: Namespace, metadata: Mapping[str, object]) -> ProfilerCapture:
        from mindie_agent.profiler.reconcile.ingest import read_trace_causality
        from mindie_agent.sim.reconciliation.projection import project_observed_step_bundle

        if not isinstance(accounting := metadata.get("accounting"), dict):
            raise InputPayloadError("capture metadata requires an accounting object", error_code="INVALID_ARGUMENTS")
        if metadata.get("scope") != args.scope or not {"capture_uri", "capture_mode", "rank"} <= metadata.keys():
            raise InputPayloadError(
                "capture metadata requires scope, capture_uri, capture_mode and rank", error_code="INVALID_ARGUMENTS",
            )

        peers = metadata.get("rank_csvs")
        rank_csvs = None
        if peers is not None:
            if not isinstance(peers, list) or not all(isinstance(peer, str) for peer in peers):
                raise InputPayloadError(
                    "rank_csvs requires an array of profiler CSV paths in rank order", error_code="INVALID_ARGUMENTS",
                )
            rank_csvs = tuple((Path(args.capture).parent / peer).resolve() for peer in peers)
        rank = metadata["rank"]
        uri = metadata["capture_uri"]
        raw_mode = "eager" if metadata.get("capture_overflow_to_eager") else metadata["capture_mode"]
        match raw_mode:
            case None | "eager" | "aclgraph_full" | "aclgraph_full_decode" | "aclgraph_piecewise":
                mode = raw_mode
            case _:
                raise InputPayloadError("invalid capture mode", error_code="INVALID_ARGUMENTS")
        driver = metadata.get("driver_version")
        if type(rank) is not int or not isinstance(uri, str) or (driver is not None and not isinstance(driver, str)):
            raise InputPayloadError("invalid capture metadata fields", error_code="INVALID_ARGUMENTS")
        kernel_csv = Path(args.kernel_csv).resolve()
        capture = ProfilerCapture(
            capture_uri=uri,
            capture_sha256=sha256_file(kernel_csv),
            scope=args.scope,
            rank=rank,
            capture_mode=mode,
            kernels=read_kernel_details(kernel_csv, rank_csvs=rank_csvs),
            accounting=decode_accounting(accounting),
            driver_version=driver,
            clock_samples=_clock_samples(metadata.get("clock_samples", [])),
        )
        if args.trace:
            bundle = read_trace_causality(Path(args.trace), project_observed_step_bundle(capture))
            capture = replace(
                capture, kernels=bundle.kernels, clock_samples=bundle.clock_samples,
                non_kernel_ledger=_legacy_ledger(bundle.non_kernel_records), trace_origin_ns=bundle.trace_origin_ns,
            )
        return capture

    def _load_cli_json(path: str) -> Mapping[str, PlainJsonValue]:
        from mindie_agent.sim.cli.inputs import CliUsageError, load_cli_json
        from mindie_agent.sim.schema.json_wire import plain_json_value

        try:
            value = plain_json_value(load_cli_json(path))
        except CliUsageError as exc:
            raise InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS") from exc
        if not isinstance(value, dict):
            raise InputPayloadError("JSON input requires an object", error_code="INVALID_ARGUMENTS")
        return value

    def reconcile_cli_report(args: Namespace) -> dict[str, object]:
        """Compile and reconcile the inputs shared by the profiler and sim product CLIs."""
        from mindie_agent.profiler.reconcile.engine import reconcile_four_layer
        from mindie_agent.profiler.reconcile.ingest import select_steady_decode_step
        from mindie_agent.sim.reconciliation.projection import project_observed_step_bundle
        from mindie_agent.sim.resolve import resolve_scenario
        from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
        from mindie_agent.sim.schema.step import StepRequest
        from mindie_agent.sim.spec import from_launch

        metadata = _load_cli_json(args.capture)
        capture = _load_capture(args, metadata)
        arg_fields = vars(args)
        raw_context = arg_fields["context"] if "context" in arg_fields else arg_fields.get("ctx")
        context = 0 if raw_context is None else int(raw_context)
        request = StepRequest(
            phase=args.phase, tokens=args.tokens, context=context, sequences=args.sequences, scope=args.scope,
            admission_mode=_PROBE,
        )
        case_path = str(arg_fields.get("case_option") or args.case)
        raw_case = _load_cli_json(case_path)
        spec, _ = from_launch(raw_case, admission_tier="structural_probe")
        case, _, _, _ = bridge_scenario_to_contracts(resolve_scenario(spec))
        observed = project_observed_step_bundle(capture)
        selection = None
        if args.scope != "subgraph" and request.phase in {"decode", "verify"}:
            batch_size = request.sequences if isinstance(request.sequences, int) else len(request.sequences)
            selection = select_steady_decode_step(
                observed, expected_layers=case.model.layers if case.runtime.parallel.pp == 1 else None,
                phase=request.phase, expected_batch_size=batch_size,
                declared_mode=mode if isinstance(mode := metadata.get("declared_mode"), str) else None,
                execution_slice=execution_slice_for_capture_mode(observed.capture_mode),
                output_tokens=_min_completion_length(metadata.get("completion_lengths", [])),
            )

        fit_capture_uris = tuple(args.fit_capture)
        expected, replay = compile_expected_step_plan(
            case, request, capture, scope=args.scope, fit_capture_uris=fit_capture_uris,
        )
        report = reconcile_four_layer(
            expected, observed, scope=args.scope, replay_at_clock=replay,
            dvfs_replay_mode=args.dvfs_mode,
            step_selection=selection, include_scorecard_3d=not bool(args.no_scorecard),
        )
        return asdict(report)

    def _align_for_origin(
        predicted: tuple[EvaluatedKernelReceipt, ...],
        physical: Mapping[OccurrenceKey, PhysicalKernelOp], observed: tuple[ObservedKernelRecord, ...],
        regions: Mapping[OccurrenceKey, str | None],
    ) -> dict[int, int]:
        from mindie_agent.profiler.reconcile.ingest import terminal_head_indices
        from mindie_agent.profiler.reconcile.op_align import align_kernels
        from mindie_agent.sim.reconciliation.projection import project_expected_kernel

        kernels = tuple(project_expected_kernel(row, physical[row.occurrence_key]) for row in predicted)
        return align_kernels(kernels, observed, regions, terminal_head_indices=terminal_head_indices(observed, kernels))

    def _select_steady_decode_step(
        capture: ProfilerCapture, *, expected_layers: int | None = None, phase: str = "decode",
        expected_batch_size: int | None = None, declared_mode: str | None = None,
        execution_slice: ReconciliationExecutionSlice | None = None, output_tokens: int | None = None,
    ) -> ObservedStepSelection:
        from mindie_agent.profiler.reconcile.ingest import select_steady_decode_step as select_step
        from mindie_agent.sim.reconciliation.projection import project_observed_step_bundle

        return select_step(
            project_observed_step_bundle(capture), expected_layers=expected_layers, phase=phase,
            expected_batch_size=expected_batch_size, declared_mode=declared_mode,
            execution_slice=execution_slice, output_tokens=output_tokens,
        )

    def _legacy_ledger(records: tuple[ObservedNonKernelRecord, ...]) -> NonKernelRecordLedger:
        from mindie_agent.sim.ir.origin_receipt import NonKernelRecord

        return NonKernelRecordLedger(tuple(
            NonKernelRecord(
                # The legacy ledger groups HCCL scheduling rows with wrappers.
                "hccl_wrapper" if row.record_kind == "hccl_aicpu_schedule" else row.record_kind,
                row.op_or_event_name, row.capture_window_id, row.rank, row.device_id,
                row.stream_id, row.task_id, row.event_gen, row.parent_edge_id, row.start_ns,
                row.duration_ns, row.join_status,
            )
            for row in records
        ))

    def _legacy_accuracy(gate: AccuracyGateSummary) -> AccuracyGateVerdict:
        from mindie_agent.sim.ir.total_values import Metric, Slot

        return AccuracyGateVerdict(
            gate.tier, gate.threshold_pct,
            Metric.present(gate.measured_mape_pct) if gate.measured_mape_pct is not None else Metric.unobserved(),
            Metric.present(gate.kendall_tau) if gate.kendall_tau is not None else Metric.unobserved(),
            gate.passed, Slot.of("unmeasurable") if gate.status == "unmeasurable" else Slot.empty(),
        )

    def _legacy_report(report: ReconciliationReport) -> SimReconciliationReport:
        from mindie_agent.sim.reconciliation.contracts import Layer1OpDiff

        # v3 adds predicted PMU fields to Layer 1. Keep the original v2 wire keys.
        ops = tuple(Layer1OpDiff(
            occurrence_key=row.occurrence_key, semantic_region=row.semantic_region,
            family=row.family, pred_aclnn_symbol=row.pred_aclnn_symbol,
            obs_kernel_name=row.obs_kernel_name, obs_kernel_type=row.obs_kernel_type,
            match_status=row.match_status, pred_core_type=row.pred_core_type,
            obs_core_type=row.obs_core_type, pred_duration_us=row.pred_duration_us,
            obs_duration_us=row.obs_duration_us, obs_wait_time_us=row.obs_wait_time_us,
            pred_l_star_us=row.pred_l_star_us, ratio_obs_over_pred=row.ratio_obs_over_pred,
            ape_pct=row.ape_pct, signed_bias_pct=row.signed_bias_pct,
            pred_mfu=row.pred_mfu, obs_mfu=row.obs_mfu,
            pred_mbu=row.pred_mbu, obs_mbu=row.obs_mbu,
            pred_bound_type=row.pred_bound_type, obs_bound_type=row.obs_bound_type,
            l_star_floor_breach=row.l_star_floor_breach, fuzzy_match=row.fuzzy_match,
            communication=row.communication, abi_diff=row.abi_diff,
            one_click_repro_cmd=row.one_click_repro_cmd, pred_duration_ns=row.pred_duration_ns,
            obs_duration_ns=row.obs_duration_ns, obs_dominant_pipe=row.obs_dominant_pipe,
            obs_block_num=row.obs_block_num, obs_mix_block_num=row.obs_mix_block_num,
            pipe_bottleneck_match=row.pipe_bottleneck_match,
        ) for row in report.layer1_ops)
        return SimReconciliationReport(
            schema_version=RECONCILIATION_REPORT_SCHEMA_V2,
            receipt_sha256=report.receipt_sha256,
            physical_plan_sha256=report.physical_plan_sha256,
            hardware_env_sha256=report.hardware_env_sha256,
            scope=report.scope,
            sku_id=report.sku_id,
            driver_version=report.driver_version,
            capture_uri=report.capture_uri,
            capture_sha256=report.capture_sha256,
            disjoint_from_fit_lineage=report.disjoint_from_fit_lineage,
            layer1_ops=ops,
            layer2_regions=report.layer2_regions,
            layer3_comms=report.layer3_comms,
            layer4_host_bubble=report.layer4_host_bubble,
            overall_step_ape_pct=report.overall_step_ape_pct,
            overall_step_signed_bias_pct=report.overall_step_signed_bias_pct,
            overall_op_mape_pct=report.overall_op_mape_pct,
            overall_op_p90_ape_pct=report.overall_op_p90_ape_pct,
            regression_flags=report.regression_flags,
            dvfs=report.dvfs,
            waterfall=report.waterfall,
            accuracy_gate=_legacy_accuracy(report.accuracy_gate) if report.accuracy_gate is not None else None,
            non_kernel_ledger=_legacy_ledger(report.non_kernel_records) if report.non_kernel_sidecar is None else None,
            non_kernel_sidecar=report.non_kernel_sidecar,
            exposed_bucket_gates=tuple((name, _legacy_accuracy(gate)) for name, gate in report.exposed_bucket_gates),
            op_residuals=report.op_residuals,
            supporting_capture_sha256s=report.supporting_capture_sha256s,
            decode_step_selection=report.decode_step_selection,
        )

    def _reconcile_legacy_capture(
        receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, capture: ProfilerCapture, *,
        scope: ReconciliationScope, subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...],
        paired_captures: CapturePair | None = None, replay_at_clock: ClockReplay | None = None,
        accuracy_tier: AccuracyTier = "tier2_in_domain_step_6pct",
        ranking_cohort_us: Sequence[tuple[float, float]] = (),
        ledger_directory: Path | None = None,
        ledger_inline_budget_bytes: int = _INLINE_LEDGER_BUDGET_BYTES,
        step_selection: ObservedStepSelection | None = None,
        dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
        ragged_row_geometry: RaggedRowGeometryWitness | None = None,
    ) -> SimReconciliationReport:
        from mindie_agent.profiler.reconcile.engine import ReconciliationCapabilityGap
        from mindie_agent.sim.schema.common import CapabilityGap

        try:
            report = reconcile_sim_capture(
                receipt, plan, capture, scope=scope, subgraph_ids=subgraph_ids, fit_capture_uris=fit_capture_uris,
                paired_captures=paired_captures, replay_at_clock=replay_at_clock, dvfs_replay_mode=dvfs_replay_mode,
                accuracy_tier=accuracy_tier, ranking_cohort_us=ranking_cohort_us, ledger_directory=ledger_directory,
                ledger_inline_budget_bytes=ledger_inline_budget_bytes, step_selection=step_selection,
                ragged_row_geometry=ragged_row_geometry, include_scorecard_3d=False,
                schema_version=RECONCILIATION_REPORT_SCHEMA_V2,
            )
        except ReconciliationCapabilityGap as exc:
            raise CapabilityGap(
                capability=exc.capability, entry=exc.entry, kind=exc.kind, code=exc.code,
                message=exc.message, affected_results=exc.affected_results,
            ) from exc
        return _legacy_report(report)

    def _bind_capture_source(metadata: CaptureCaseMetadata, path: Path, rank: int, digest: str) -> ProfilerCapture:
        from mindie_agent.sim.reconciliation.contracts import CaptureAccounting

        return ProfilerCapture(
            f"capture://profiler/device/{digest}", digest, "model", rank,
            "eager" if metadata.capture_overflow_to_eager else metadata.execution_slice,
            read_kernel_details(path, rank_csvs=()), CaptureAccounting(0, 0, 0, 0, 0),
        )

    def _capture_prediction(
        metadata: CaptureCaseMetadata, profile: CaptureProfile, capture: ProfilerCapture, selection: ObservedStepSelection,
        fit_capture_uris: tuple[str, ...], prediction_api: CapturePredictionApi, dvfs_replay_mode: DvfsReplayMode,
    ) -> tuple[SimReconciliationReport | None, str | None]:
        from mindie_agent.profiler.reconcile.ingest import (
            restrict_capture,
            runner_iteration_windows,
            structure_event_for_kernel,
        )
        from mindie_agent.sim.catalog.hardware_family import normalize_hw_family
        from mindie_agent.sim.ir.total_values import Slot
        from mindie_agent.sim.model_catalog import customize_model_spec, load_model
        from mindie_agent.sim.reconciliation.projection import project_observed_step_bundle
        from mindie_agent.sim.reconciliation.ruler import observed_clock_replay
        from mindie_agent.sim.schema.common import CapabilityGap, ModelingError
        from mindie_agent.sim.schema.step import StepRequest
        from mindie_agent.sim.schema.workload import RequestView

        model = metadata.model_key
        if model is None and metadata.csv_path is not None:
            config = metadata.csv_path.with_name("config.json")
            if config.is_file():
                model = str(config)
        if model is None or metadata.hardware is None or metadata.ep is None:
            return None, "missing_structural_metadata"
        capture_mode = execution_slice_for_capture_mode(capture.capture_mode)
        if capture_mode is None:
            return None, "missing_rank_or_execution_slice"
        prompt = profile.prompt_tokens
        output = profile.output_tokens if profile.output_tokens is not None else metadata.output_tokens
        prefill = selection.reason == "prefill_only"
        batch, queries = selection.observed_batch_size, selection.observed_query_tokens
        context = prompt
        if prefill:
            window = next((window for window in runner_iteration_windows(capture.kernels)
                           if window.phase == "prefill"), None)
            if window is None or prompt is None:
                return None, "missing_profiled_prefill_window"
            batch = window.batch or profile.active_batch_size
            if not batch:
                return None, "missing_profiled_request_geometry"
            rows = capture.kernels[window.start:window.commit or window.stop]
            measured_queries = {
                prod(row.input_shapes[1]) for row in rows
                if row.input_shapes and len(row.input_shapes) > 1 and row.input_shapes[1]
                and structure_event_for_kernel(0, row).role == "embedding"
            }
            if len(measured_queries) > 1:
                return None, "ambiguous_profiled_prefill_geometry"
            measured = next(iter(measured_queries), None)
            context = profile.prefill_context_tokens
            if context is None:
                if measured != prompt * batch:
                    return None, "missing_profiled_prefill_context"
                context = 0
            remaining = (prompt - context) * batch
            budget = profile.max_num_batched_tokens
            if profile.enable_chunked_prefill is True and budget is None:
                return None, "missing_profiled_prefill_token_budget"
            if budget is not None and profile.enable_chunked_prefill is not False:
                remaining = min(remaining, budget)
            if measured is not None and measured > remaining:
                return None, "profiled_prefill_geometry_exceeds_budget"
            queries = remaining if measured is None else measured
            bundle = restrict_capture(project_observed_step_bundle(capture), rows)
            capture = replace(
                capture, kernels=bundle.kernels, accounting=bundle.accounting, trace_origin_ns=bundle.trace_origin_ns,
                non_kernel_ledger=_legacy_ledger(bundle.non_kernel_records),
                clock_samples=bundle.clock_samples, exposed_buckets_us=bundle.exposed_buckets_us,
            )
        if prompt is None or context is None or output is None or not batch or not queries:
            return None, "missing_profiled_request_geometry"
        geometry = None
        padded_decode_batch: int | None = None
        if prefill:
            width, remainder = divmod(queries, batch)
            if remainder:
                return None, "missing_profiled_row_geometry_evidence"
            request = StepRequest("prefill", width, context, batch, scope="model", admission_mode=_PROBE)
        elif selection.ragged_row_geometry is not None:
            try:
                geometry = _capture_row_geometry(selection, capture_mode)
            except ValueError as exc:
                return None, str(exc)
            views: list[RequestView] = []
            for owner, ctx, (lo, hi) in zip(
                geometry.row_owners, geometry.contexts, pairwise(geometry.offsets), strict=True,
            ):
                if owner is None:
                    continue
                width = sum(geometry.valid_mask[lo:hi])
                proposals = width - 1 if metadata.spec_k else 0
                if proposals > metadata.spec_k:
                    return None, "ragged_row_speculative_width_mismatch"
                views.append(RequestView.create(
                    owner, width - proposals, ctx, True, "decode",
                    padded_q_len=hi - lo, draft_proposal_tokens=proposals, state_slot=Slot.of(len(views)),
                ))
            padded_decode_batch = (
                geometry.padded_batch if queries == geometry.padded_batch * max(geometry.live_widths) else None
            )
            request = StepRequest(
                "decode", max(geometry.live_widths), context, batch, scope="model",
                requests=views, padded_tokens=queries, admission_mode=_PROBE,
            )
        else:
            # A declared witness must bind to this CSV, rank and step before replay.
            if profile.has_ragged_row_geometry_decl:
                return None, "missing_profiled_row_geometry_evidence"
            expected_width = (metadata.spec_k or 0) + 1
            if queries == batch * expected_width or (
                metadata.spec_method in {"dflash", "dflash2", "dspark"}
                and queries % batch == 0
                and queries // batch >= expected_width
            ):
                request = StepRequest("decode", queries // batch, context, batch, scope="model", admission_mode=_PROBE)
            elif (
                capture_mode in {"aclgraph_full_decode", "aclgraph_piecewise"}
                and not profile.has_explicit_active_batch_size
                and queries > batch * expected_width
                and queries % expected_width == 0
            ):
                padded_decode_batch = queries // expected_width
                proposals = expected_width - 1 if metadata.spec_k else 0
                views = [
                    RequestView.create(
                        f"req_{idx}", expected_width - proposals, context, True, "decode",
                        padded_q_len=expected_width, draft_proposal_tokens=proposals, state_slot=Slot.of(idx),
                    )
                    for idx in range(batch)
                ]
                request = StepRequest(
                    "decode", expected_width, context, batch, scope="model",
                    requests=views, padded_tokens=queries, admission_mode=_PROBE,
                )
            else:
                return None, "missing_profiled_row_geometry_evidence"
        if metadata.spec_k and metadata.observed_acceptance_length is None:
            return None, "missing_observed_acceptance"

        quant = metadata.quant.casefold() if metadata.quant is not None else None
        if quant == "fp8" and normalize_hw_family(metadata.hardware) == "a5":
            indices = set(selection.row_indices)
            if any(
                "dynamicmxquant" in (row.name.casefold(), row.kernel_type.casefold())
                for index, row in enumerate(capture.kernels)
                if prefill or (row.source_row_index if row.source_row_index is not None else index) in indices
            ):
                quant = "mxfp8"
        graph_mode = {"eager": "none", "aclgraph_piecewise": "piecewise", "aclgraph_full_decode": "decode_only_graph_capture"}
        options: dict[str, CaptureOption] = {
            "dp": metadata.dp, "tp": metadata.tp, "ep": metadata.ep, "pp": metadata.pp, "sp": metadata.sp,
            "pcp": metadata.pcp, "dcp": metadata.dcp, "prompt_tokens": prompt, "output_tokens": output,
            "concurrency": batch, "graph_capture_mode": graph_mode[capture_mode], "admission_mode": _PROBE,
        }
        optional = {
            "layers": metadata.num_layers,
            "quant": quant if quant != "w8a8-dynamic" else "w8a8",
            "kv_cache_dtype": metadata.kv_cache_dtype,
            "pp_layer_partition": profile.pp_layer_partition or None,
            "enable_force_eplb": profile.force_eplb if metadata.ep > 1 else None,
            "enable_fused_mc2": profile.enable_fused_mc2,
            "spec_method": metadata.spec_method if metadata.spec_k else None,
            "mtp_proposal_tokens": metadata.spec_k or None,
            "mtp_acceptance_length": metadata.observed_acceptance_length,
            "max_num_batched_tokens": profile.max_num_batched_tokens,
            "enable_chunked_prefill": profile.enable_chunked_prefill,
        }
        options.update({key: value for key, value in optional.items() if value is not None})
        try:
            prefix = profile.first_k_dense_replace
            scaled_experts = profile.scaled_experts
            model_input: ModelInput = model
            # A pruned checkpoint can retain the launch's EP flag after removing
            # every routed layer. Dense kernels have no expert group to lower.
            if (prefix is not None or scaled_experts is not None or profile.observed_local_experts is not None
                    or (metadata.ep > 1 and metadata.num_layers is not None)):
                base = load_model(model)
                # Dense receipts record zero for both expert count and dense-prefix replacement.
                if prefix == 0 and scaled_experts == 0 and base.num_experts == 0:
                    prefix = None
                orig_experts = profile.orig_experts if profile.orig_experts is not None else base.num_experts
                if scaled_experts is not None and scaled_experts > orig_experts:
                    return None, "invalid_scaled_experts"
                expert_override = scaled_experts if scaled_experts is not None and scaled_experts < orig_experts else None
                pruned = customize_model_spec(
                    base, layers=metadata.num_layers, first_k_dense_replace=prefix, n_routed_experts=expert_override,
                )
                if metadata.ep > 1 and not pruned.num_experts:
                    options["ep"] = 1
                    options.pop("enable_force_eplb", None)
                if expert_override is not None:
                    options["n_routed_experts"] = expert_override
                elif scaled_experts is None and profile.observed_local_experts is not None:
                    inferred_total_experts = profile.observed_local_experts * max(1, metadata.ep)
                    if max(2, pruned.top_k) <= inferred_total_experts < pruned.num_experts:
                        options["n_routed_experts"] = inferred_total_experts
                if prefix is not None:
                    model_input = {"catalog_key": model, "first_k_dense_replace": prefix}
                    if metadata.num_layers is not None:
                        model_input = {**model_input, "layers": metadata.num_layers}
            # The public composer accepts a catalog declaration with structural overrides.
            active_api = (
                cast(CapturePredictionApi, default_capture_prediction_api())
                if isinstance(prediction_api, ModuleType)
                else prediction_api
            )
            compose = cast(_ComposeCaptureModel, active_api.compose_case)
            from mindie_agent.sim.schema.runtime_contracts import reject_diagnostic_case

            case = compose(model_input, metadata.hardware, options=options)
            reject_diagnostic_case(case)
            if capture_mode == "aclgraph_full_decode" and (
                geometry is not None
                or padded_decode_batch is not None
                or metadata.spec_method in {"dflash", "dflash2", "dspark"}
            ):
                runtime = replace(
                    case.runtime, graph_capture_keys=(queries,),
                    decode_cudagraph_capture_request_sizes=(padded_decode_batch,)
                    if padded_decode_batch is not None else case.runtime.decode_cudagraph_capture_request_sizes,
                )
                if metadata.spec_method in {"dflash", "dflash2", "dspark"}:
                    runtime = replace(
                        runtime,
                        speculative_input=replace(
                            runtime.speculative_input, draft_capture_bucket=Slot.of(queries),
                        ),
                    )
                case = replace(case, runtime=runtime)
            elif capture_mode == "aclgraph_piecewise" and (geometry is not None or padded_decode_batch is not None):
                case = replace(case, runtime=replace(case.runtime, piecewise_capture_keys=(queries,)))
            evaluation = active_api.evaluate_step(case, request)
            _reject_diagnostic(evaluation, evaluation.evaluated_origin.provenance_tier)
            if evaluation.physical_plan.execution_envelope.present:
                _reject_diagnostic(evaluation.physical_plan.execution_envelope.value.provenance_tier)
            table = evaluation.primitive_table.value if evaluation.primitive_table.present else None
            return _reconcile_legacy_capture(
                evaluation.evaluated_origin, evaluation.physical_plan, capture, scope="model",
                fit_capture_uris=fit_capture_uris, step_selection=None if prefill else selection,
                dvfs_replay_mode=dvfs_replay_mode, ragged_row_geometry=geometry,
                replay_at_clock=observed_clock_replay(case, table, request.scope),
            ), None
        except CapabilityGap as exc:
            return None, exc.code
        except (ValueError, ModelingError) as exc:
            return None, str(exc).split(":", 1)[0]

    def _evaluate_capture_case(
        metadata: CaptureCaseMetadata, *, prediction_api: CapturePredictionApi | None = None,
        fit_capture_uris: tuple[str, ...] = (), dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
    ) -> CaptureCaseEvaluation:
        """Select the observed device step before evaluating the prediction."""
        from mindie_agent.sim.observations.captures import read_capture_profile
        from mindie_agent.sim.schema.common import ModelingError

        if metadata.quarantine_reason or metadata.csv_path is None:
            return CaptureCaseEvaluation(metadata.case_id, reason=metadata.quarantine_reason or "missing_csv")

        path = metadata.csv_path
        digest = sha256_file(path)
        geometry_metadata = path.with_name("capture_meta.json")
        document: Mapping[str, object] = {}
        if geometry_metadata.is_file():
            try:
                document = _load_cli_json(str(geometry_metadata))
            except InputPayloadError as exc:
                return CaptureCaseEvaluation(metadata.case_id, reason=str(exc))
        archived_result = document.get("result", document)
        archived_options = (
            archived_result.get("additional_config", document.get("additional_config"))
            if isinstance(archived_result, Mapping) else document.get("additional_config")
        )
        try:
            profile = read_capture_profile(metadata, path, archived_options=archived_options)
        except (ModelingError, TypeError) as exc:
            return CaptureCaseEvaluation(metadata.case_id, reason=str(exc).split(":", 1)[0])
        if profile.scaled_layers is not None:
            if metadata.num_layers is not None and metadata.num_layers != profile.scaled_layers:
                return CaptureCaseEvaluation(metadata.case_id, reason="capture_scaled_layers_mismatch")
            metadata = replace(metadata, num_layers=profile.scaled_layers)
        if profile.source_sha256 is not None and profile.source_sha256 != digest:
            return CaptureCaseEvaluation(metadata.case_id, reason="capture_digest_mismatch")
        capture = _bind_capture_source(metadata, path, metadata.rank or 0, digest)
        if profile.interval_ns is not None:
            start, end = profile.interval_ns
            rows = tuple(row for row in capture.kernels if start <= row.start_ns < end)
            if any(row.interval_ns[1] > end for row in rows):
                return CaptureCaseEvaluation(metadata.case_id, reason="ambiguous_membership")
            capture = replace(capture, kernels=rows)
        layers = metadata.num_layers if metadata.pp == 1 else None
        if profile.pp_layer_partition:
            stage = capture.rank // (metadata.tp * metadata.pcp) % metadata.pp
            layers = profile.pp_layer_partition[stage]
        selection = _select_steady_decode_step(
            capture, expected_layers=layers, phase=profile.phase, expected_batch_size=profile.active_batch_size,
            output_tokens=profile.output_tokens,
        )
        if selection.status == "selected" and "ragged_row_geometry" in document:
            try:
                profile = replace(profile, has_ragged_row_geometry_decl=True)
                geometry = _rank_step_geometry(document["ragged_row_geometry"], capture.rank, digest, selection)
                selection = replace(selection, ragged_row_geometry=geometry)
            except ValueError as exc:
                return CaptureCaseEvaluation(metadata.case_id, selection, digest, capture.rank, reason=str(exc))
        record = CaptureCaseEvaluation(
            metadata.case_id, selection, capture.capture_sha256, capture.rank, reason=selection.reason,
        )
        if prediction_api is not None and (selection.status == "selected" or selection.reason == "prefill_only"):
            report, reason = _capture_prediction(metadata, profile, capture, selection, fit_capture_uris, prediction_api, dvfs_replay_mode)
            return replace(record, report=report, reason=reason or selection.reason)
        return record

    _DeviceCaseKey = tuple[Path | None, int | None, ReconciliationExecutionSlice | None, bool, str | None, int | None, str]

    def _device_case_key(case: CaptureCaseMetadata) -> _DeviceCaseKey:
        _, _, tail = case.case_id.partition("::")
        return (case.csv_path, case.rank, case.execution_slice, case.capture_overflow_to_eager,
                case.model_key, case.num_layers, tail.partition("::")[0])

    def _score_capture_cases(
        cases: Sequence[CaptureCaseMetadata], *, out: Path | str | None = None, workers: int = 1,
        prediction_api: CapturePredictionApi | None = None, fit_capture_uris: tuple[str, ...] = (), dvfs_replay_mode: DvfsReplayMode = "scalar_callback",
    ) -> CaptureRescore:
        """Reconcile each device capture once and retain the separate HTTP case records."""
        import json
        from functools import partial

        from mindie_agent.sim.reconciliation.ruler import (
            evaluate_capture_case as evaluate_registered_case,
        )
        from mindie_agent.sim.sweep.mapreduce import map_ordered

        if workers < 1:
            raise ValueError("capture_rescore_workers_must_be_positive")
        distinct: dict[_DeviceCaseKey, CaptureCaseMetadata] = {}
        links = []
        for case in cases:
            if case.quarantine_reason or case.csv_path is None:
                continue
            key = _device_case_key(case)
            representative = distinct.setdefault(key, case)
            links.append((case.case_id, representative.case_id))
        if isinstance(prediction_api, ModuleType):
            prediction_api = cast(CapturePredictionApi, default_capture_prediction_api())
        evaluate = partial(
            _evaluate_capture_case, prediction_api=prediction_api, fit_capture_uris=fit_capture_uris,
            dvfs_replay_mode=dvfs_replay_mode,
        )
        if workers == 1 or not distinct:
            observations = tuple(map(evaluate, distinct.values()))
        else:
            registered_evaluate = partial(
                evaluate_registered_case, prediction_api=prediction_api, fit_capture_uris=fit_capture_uris,
                dvfs_replay_mode=dvfs_replay_mode,
            )
            observations = tuple(map_ordered(
                partial(_evaluate_in_worker, registered_evaluate), tuple(distinct.values()),
                granted_workers=min(workers, len(distinct)),
            ))
        result = CaptureRescore(tuple(cases), observations, tuple(links))
        if out is not None:
            from mindie_agent.core.io import atomic_write_text
            from mindie_agent.sim.schema.json_wire import json_payload

            case_rows = [
                asdict(replace(case, csv_path=Path(case.csv_path.name) if case.csv_path else None))
                for case in cases
            ]
            payload = {
                "timing_basis": "steady_device_window",
                "cases": case_rows,
                "device_observations": tuple(asdict(observation) for observation in observations),
                "device_case_links": links,
            }
            atomic_write_text(out, json.dumps(json_payload(payload), allow_nan=False) + "\n")
        return result

    class _ReconciliationRuntime:
        read_kernel_details = staticmethod(read_kernel_details)
        align_for_origin = staticmethod(_align_for_origin)
        select_steady_decode_step = staticmethod(_select_steady_decode_step)
        reconcile_four_layer = staticmethod(_reconcile_legacy_capture)
        evaluate_capture_case = staticmethod(_evaluate_capture_case)
        score_capture_cases = staticmethod(_score_capture_cases)

        @staticmethod
        def reconcile_case_from_cli_args(args: Namespace) -> JsonObject:
            return normalize_json_object(reconcile_cli_report(args))

    register_reconciliation_runtime(_ReconciliationRuntime())
    return reconcile_cli_report


def reconcile_case_from_cli_args(args: Namespace) -> dict[str, object]:
    return install_reconciliation_runtime()(args)


_CAPTURE_SCENARIO_CACHE: dict[object, object] = {}


def _opt_int_or(value: object, default: int) -> int:
    if isinstance(value, (int, float)):
        return int(value) or default
    if isinstance(value, str) and value.strip():
        return int(value) or default
    return default


def _opt_int(value: object) -> int | None:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip():
        return int(value)
    return None


def _opt_float(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        return float(value)
    return None


def _opt_int_tuple(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or not value:
        return None
    out: list[int] = []
    for item in value:
        parsed = _opt_int(item)
        if parsed is None:
            return None
        out.append(parsed)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class _CleanSheetStepEval:
    primitive_table: object
    evaluated_origin: object
    physical_plan: object
    runtime: object


def _compose_clean_capture_case(
    model: object, hardware: str, *, options: Mapping[str, object],
) -> object:
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.spec import (
        UNSET,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        SimulationSpec,
        SpeculationSpec,
        WorkloadSpec,
    )
    from mindie_agent.sim.spec.override_codec import parse_spec_method

    if TYPE_CHECKING:
        from mindie_agent.sim.spec import GraphCaptureMode

    tp = _opt_int_or(options.get("tp"), 1)
    dp = _opt_int_or(options.get("dp"), 1)
    ep = _opt_int_or(options.get("ep"), 1)
    pp = _opt_int_or(options.get("pp"), 1)
    pcp = _opt_int_or(options.get("pcp"), 1)
    dcp = _opt_int_or(options.get("dcp"), 1)
    sp = bool(options["sp"]) if "sp" in options else UNSET
    force_eplb = bool(options["enable_force_eplb"]) if "enable_force_eplb" in options else UNSET
    if force_eplb is True and ep <= 1:
        raise ModelingError("force_eplb_requires_compatible_communicator")
    if isinstance(model, Mapping):
        model_key = str(model["catalog_key"])
        layers_raw = _opt_int(model["layers"] if "layers" in model else options.get("layers"))
    else:
        model_key = str(model)
        layers_raw = _opt_int(options.get("layers"))
    gm_val = options.get("graph_capture_mode")
    raw_gm = str(gm_val).lower() if gm_val else "none"
    cap_mode: GraphCaptureMode = (
        "eager" if raw_gm in {"none", "eager"}
        else ("piecewise" if raw_gm == "piecewise" else "full")
    )
    world = max(1, tp * dp * pp * pcp)
    pp_partition = _opt_int_tuple(options.get("pp_layer_partition"))
    fused_mc2_opt = _opt_int(options.get("enable_fused_mc2"))
    mtp_prop = _opt_int(options.get("mtp_proposal_tokens"))
    mtp_acc = _opt_float(options.get("mtp_acceptance_length"))
    prompt_opt = _opt_int(options.get("prompt_tokens"))
    output_opt = _opt_int(options.get("output_tokens"))
    conc_opt = _opt_int(options.get("concurrency"))
    max_batched_opt = _opt_int(options.get("max_num_batched_tokens"))
    routed_opt = _opt_int(options.get("n_routed_experts"))
    spec = SimulationSpec(
        model=model_key,
        hardware=HardwareTarget(sku=hardware, num_devices=world),
        parallel=ParallelSpec(
            tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp, sp=sp,
            pp_layer_partition=pp_partition if pp_partition is not None else UNSET,
        ),
        opt=OptimizationSpec(
            quant=str(options["quant"]) if options.get("quant") else UNSET,
            kv_cache_dtype=str(options["kv_cache_dtype"]) if options.get("kv_cache_dtype") else UNSET,
            graph_capture=cap_mode,
            fused_mc2=fused_mc2_opt if fused_mc2_opt is not None else UNSET,
            force_eplb=force_eplb,
        ),
        speculation=SpeculationSpec(
            method=(
                parse_spec_method(str(options["spec_method"]), "speculation.method")
                if options.get("spec_method")
                else UNSET
            ),
            proposal_tokens=mtp_prop if mtp_prop else UNSET,
            observed_acceptance_length=mtp_acc if mtp_acc is not None else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_opt if prompt_opt else UNSET,
            output_tokens=output_opt if output_opt else UNSET,
            concurrency=conc_opt if conc_opt else UNSET,
            max_num_batched_tokens=max_batched_opt if max_batched_opt else UNSET,
            chunked_prefill=(
                bool(options["enable_chunked_prefill"])
                if options.get("enable_chunked_prefill") is not None
                else UNSET
            ),
        ),
        expert=ExpertOverrides(
            layers=layers_raw if layers_raw is not None else UNSET,
            n_routed_experts=routed_opt if routed_opt is not None else UNSET,
        ),
        admission_tier="counterfactual_hypothesis" if layers_raw is not None else "structural_probe",
    )
    scenario = resolve_scenario(spec)
    case, _, _, _ = bridge_scenario_to_contracts(scenario)
    if len(_CAPTURE_SCENARIO_CACHE) > 64:
        _CAPTURE_SCENARIO_CACHE.clear()
    case_key = (case.model.name, case.machine.sku, case.model.layers, case.runtime.parallel)
    _CAPTURE_SCENARIO_CACHE[id(case)] = scenario
    _CAPTURE_SCENARIO_CACHE[case_key] = scenario
    return case


def _evaluate_clean_capture_step(case: object, request: object) -> _CleanSheetStepEval:
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.resolve.scenario import ResolvedScenario
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import StepRequest
    from mindie_agent.sim.spec import (
        UNSET,
        DecodeRequest,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        PrefillRequest,
        SimulationSpec,
    )

    if TYPE_CHECKING:
        from mindie_agent.sim.spec import StepWorkloadRequest

    assert isinstance(case, Case) and isinstance(request, StepRequest)
    case_key = (case.model.name, case.machine.sku, case.model.layers, case.runtime.parallel)
    cached = _CAPTURE_SCENARIO_CACHE.get(id(case)) or _CAPTURE_SCENARIO_CACHE.get(case_key)
    scenario: ResolvedScenario | None = cached if isinstance(cached, ResolvedScenario) else None
    if scenario is None:
        p = case.runtime.parallel
        world = max(1, p.tp * p.dp * p.pp * p.pcp)
        spec = SimulationSpec(
            model=case.model.name,
            hardware=HardwareTarget(sku=case.machine.sku, num_devices=world),
            parallel=ParallelSpec(tp=p.tp, dp=p.dp, ep=p.ep, pp=p.pp, pcp=p.pcp, dcp=p.dcp),
            opt=OptimizationSpec(
                quant=case.model.quant.value.name if case.model.quant.present else UNSET,
                graph_capture=(
                    "eager" if case.runtime.graph_capture_mode in {"none", "eager"}
                    else ("piecewise" if case.runtime.graph_capture_mode == "piecewise" else "full")
                ),
            ),
            expert=ExpertOverrides(layers=case.model.layers),
            admission_tier="counterfactual_hypothesis",
        )
        scenario = resolve_scenario(spec)
    if case.runtime.graph_capture_keys or case.runtime.piecewise_capture_keys:
        scenario = replace(
            scenario,
            capture=replace(
                scenario.capture,
                decode_capture_buckets=(
                    tuple(case.runtime.graph_capture_keys)
                    if case.runtime.graph_capture_keys
                    else scenario.capture.decode_capture_buckets
                ),
                piecewise_capture_buckets=(
                    tuple(case.runtime.piecewise_capture_keys)
                    if case.runtime.piecewise_capture_keys
                    else scenario.capture.piecewise_capture_buckets
                ),
            ),
        )
    views = tuple(request.requests) if request.requests else ()
    bs = len(views) if views else (request.sequences if isinstance(request.sequences, int) else len(request.sequences))
    step_req: StepWorkloadRequest
    if request.phase == "prefill":
        step_req = PrefillRequest(bs=max(1, bs), prompt_len=max(1, request.tokens + request.context), prefix_len=max(0, request.context), request_views=views)
    else:
        step_req = DecodeRequest(bs=max(1, bs), ctx=max(1, request.context), request_views=views)
    resolved = resolve_step(scenario, step_req)
    if request.padded_tokens and request.padded_tokens != resolved.padded_tokens:
        resolved = replace(resolved, padded_tokens=request.padded_tokens)
    compiled = admit_and_compile_step(resolved, evaluate=True)
    return _CleanSheetStepEval(
        primitive_table=Slot.of(scenario.hardware.primitive_table),
        evaluated_origin=compiled.evaluated_origin.value,
        physical_plan=compiled.physical_plan,
        runtime=case.runtime,
    )


class _CleanSheetCaptureApi:
    """Picklable clean-sheet ``CapturePredictionApi`` backed by ``sim.spec``/``resolve``/``frontend``."""

    def compose_case(
        self, model: object, hardware: str, *, options: Mapping[str, object],
    ) -> object:
        return _compose_clean_capture_case(model, hardware, options=options)

    def evaluate_step(self, case: object, request: object, /) -> _CleanSheetStepEval:
        return _evaluate_clean_capture_step(case, request)


def default_capture_prediction_api() -> _CleanSheetCaptureApi:
    """Return a clean-sheet ``CapturePredictionApi`` backed by ``sim.spec``/``resolve``/``frontend``."""
    return _CleanSheetCaptureApi()
