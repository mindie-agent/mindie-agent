# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finalize physical work and reporting rows from an evaluated Sim step.

[Role] Project evaluated occurrence receipts into origin and export records.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from statistics import median
from types import MappingProxyType
from typing import (
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
    Unpack,
    overload,
    runtime_checkable,
)

from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_ENTRY_PREFIX,
)
from mindie_agent.contracts.ir.spine import (
    EvaluationReceipt,
    FractionMetric,
    Interval,
    LinkUtil,
    OpEvalMetrics,
    PhysicalBound,
)
from mindie_agent.contracts.reconciliation import error_percent
from mindie_agent.sim.catalog.hardware_family import BYTES_PER_GB, resolve_sku_host_dma_rates
from mindie_agent.sim.catalog.npu_checkpoints import normalize_hw_family, resolve_default_checkpoint
from mindie_agent.sim.export.bundle import ExportBundle as WireExportBundle
from mindie_agent.sim.export.kernel_catalog import (
    classify_stream_index,
    classify_submodule,
    classify_task_type,
    extract_layer_index,
    extract_semantic_atoms,
    resolve_ascend_kernel_identity,
    resolve_comm_domain_tag,
    resolve_operator_display_dtype,
    strip_op_prefix,
)
from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv, canonical_sha256
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.leaf_linkage import CaptureAndCalibrationLineage
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.memory_ledger import ResidentMemoryLedger
from mindie_agent.sim.ir.op_extended_contracts import RegionTensorObligation
from mindie_agent.sim.ir.origin_receipt import (
    BoundType,
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    RepresentativeDetailRef,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelPlan,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.pipeline_schedule import KernelMicroarchTelemetry, KernelPipelineSchedule
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, LookupResult, Metric, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.residency import resolve_ledger_workspace_tokens
from mindie_agent.sim.prediction.collectives.ports import (
    VALID_HOST_DIRECTIONS,
    RootComplexKey,
    host_transfer_demand,
)
from mindie_agent.sim.prediction.execution.layer_runs import discover_layer_cohorts
from mindie_agent.sim.prediction.memory_accounting import (
    _resolve_case_overrides,
    compute_memory_quant_ledger,
)
from mindie_agent.sim.prediction.memory_traffic import ModelTrafficReceipt, seal_model_traffic
from mindie_agent.sim.prediction.network.peaks import (
    _resolve_speculative_tokens,
    extract_hardware_peaks,
    lookup_step_transport_obligation,
    occurrence_transport_bound_ms,
    step_transport_bound_ms,
)
from mindie_agent.sim.prediction.operator_analysis import (
    cohort_sequence_counts as _cohort_sequence_counts,
)
from mindie_agent.sim.prediction.operators.attention.leaf import RECTANGULAR_SEQUENCE_LAYOUTS
from mindie_agent.sim.prediction.runtime.exposed_clocks import (
    AdditiveClocks,
    ClockInterval,
    CrossStepClocks,
    CrossStepWait,
    ExposedClocks,
    OriginReplayClocks,
    kernel_clock_occurrence,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval,
    attribute_stream0_intervals,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    DEFAULT_SECTOR_BYTES,
    AddressRun,
    DirectionalAccessRecord,
    SectorCoverage,
    _coverage_from_geometry,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import _table_band_p50
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.reconciliation.ruler import require_reconciliation_runtime
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef, datapath_for_die
from mindie_agent.sim.schema.export_format import EXPOSED_BUCKET_MAP
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import FrozenJsonObject, FrozenJsonValue, declared_field
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    PlainJsonValue,
    WireEncoder,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, ResidentMemoryReceipt
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OpSpec,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import GlobalRank, ReshardAction
from mindie_agent.sim.schema.physical_mechanisms import StreamId
from mindie_agent.sim.schema.report import (
    ARCHETYPE_ORDER_FALLBACK,
    BINDING_STATE_BOUND,
    BINDING_STATE_MEASURED,
    BINDING_STATE_UNBOUND_FORMULA,
    BOUND_DISPLAY_LABELS,
    CANONICAL_EXPORT_SUBMODULES,
    CERT_FABRIC_RESOURCE_NAME,
    CERT_HOST_RC_D2H_NAME,
    CERT_HOST_RC_H2D_NAME,
    CERT_LOCAL_RESOURCE_NAMES,
    CERT_RESOURCE_NAMES,
    DEFAULT_GAP_RADAR_TOP_K,
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEFAULT_SCENARIO_PROMPT_TOKENS,
    DEPLOYMENT_MODE_LABELS,
    EXPORT_BUNDLE_V3_SCHEMA,
    KERNEL_STATUS_NEW_OP,
    KIB_BYTES,
    LAUNCH_BOUND_SHORT_US,
    LAUNCH_BOUND_WORK_SHARE,
    MAX_EXPLICIT_LAYER_LABELS,
    MIB_BYTES,
    MIN_DENOM_EPS,
    MIN_POSITIVE_SECONDS,
    MODE_MODELING,
    MODE_SIMULATION,
    NS_PER_MS,
    NS_PER_US,
    OVERLAP_EXPOSED_EPS_US,
    SUB_ATTN_RES,
    TB_BYTES,
    US_PER_MS,
    US_PER_SECOND,
    AscendKernelDescriptor,
    ExportBundle,
    GapRadarRow,
    KernelObservationRow,
    LayerArchetypeSpec,
    OccurrenceBound,
    OccurrenceWork,
    OperatorExportRow,
    OriginReceipt,
    ReconciliationSummary,
    SlaDimensionReceipt,
    StepKpiReceipt,
    TraceScheduleEntry,
    format_attnres_depth_note,
    op_dur_int_ns,
    op_exposed_int_ns,
    op_lstar_int_ns,
)
from mindie_agent.sim.schema.scenario import (
    CoDesignOpportunity,
    DualTrackBoundSummary,
    MacroWallTrigger,
    evaluate_macro_wall_trigger,
)
from mindie_agent.sim.schema.step import (
    NS_PER_SECOND,
    CaseInput,
    EngineStepReceipt,
    FusedPipelineDescriptor,
    OccurrenceTopology,
    OperatorSequenceRow,
    OpOccurrence,
    PrimitiveTableLike,
    ReplayMemoryContract,
    StageId,
    StageReceipt,
    StepEvaluation,
    StepRequest,
    WorkItem,
    compute_acceptance_tail_closure,
    inward_floor_ns,
    resolve_arch_family_tag,
    resolve_barrier_predecessors,
)
from mindie_agent.sim.schema.step import (
    OriginStepEvaluation as OriginStepEvaluation,
)
from mindie_agent.sim.schema.step import (
    OriginStepRow as OriginStepRow,
)
from mindie_agent.sim.schema.structure_native import WireMap, WireValue
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.contracts import (
    FusedRegionSummary,
    TensorRangeObligation,
    compose_step_obligations,
)

_RECURRENT_MICRO_PATTERN = re.compile(r"^(.*)\.(recurrent_scan|chunk_kda)(\d+)$")
_RECOVER_SSM_MICRO_PATTERN = re.compile(r"^(?:(s\d+)\.)?l\d+\.(recover_ssm_commit\w*)$")
_RECOVER_SSM_KERNEL_NAME = "RecoverSSMStateCommit"
_RECOVER_SSM_ROLE_CLEAN_RE = re.compile(r"\s*\(×\d+\s*layers?\)\s*$")
_HIDDEN_WIRE: Mapping[str, bool] = MappingProxyType({"wire": False})
_MIN_FUSED_PIPELINE_MEMBERS = 2
_PERCENT = 100.0
_REWRITE_FORMULA_PREFIX = "rewrite_formula:"
_FLOPS_PER_TERAFLOP = 1_000_000_000_000


_Value = TypeVar("_Value")
_CollapsedGroup = tuple[str, int, int, int | None, str]
_Transport = Mapping[str, FrozenJsonValue]
_Structure = Mapping[tuple[int, int, str], Mapping[str, PlainJsonValue]]


def _slot_value(value: Slot[_Value]) -> _Value | None:
    return value.value if value.present else None


def _number(value: WireValue | JsonTree, key: str) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(f"origin_number_expected:{key}")


def _numeric_metric(value: float | None) -> Metric[float]:
    if value is None:
        return Metric.unobserved()
    return Metric.present(value)


def _runtime_record(case: Case, key: str) -> WireMap:
    field = _slot_value(declared_field(case.runtime.metadata, key))
    return field if isinstance(field, Mapping) else {}


def _count(value: WireValue | PlainJsonValue, key: str) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"origin_integer_expected:{key}")


def _json_fields(fields: WireMap) -> JsonObject:
    return {key: project_json(value) for key, value in fields.items()}


@dataclass(frozen=True, slots=True)
class OriginOperatorExportRow(OperatorExportRow):
    capture_lineage: CaptureAndCalibrationLineage | None = None
    physical_inputs: tuple[PhysicalTensorLayout, ...] = ()
    physical_outputs: tuple[PhysicalTensorLayout, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            **OperatorExportRow.wire_fields(self, encode),
            "capture_lineage": encode(self.capture_lineage),
            "physical_inputs": encode(self.physical_inputs),
            "physical_outputs": encode(self.physical_outputs),
        }


@dataclass(frozen=True, slots=True)
class OriginExportBundle(WireExportBundle):
    evaluated_origins: tuple[EvaluatedOriginReceipt, ...] = field(default=(), repr=False, metadata=_HIDDEN_WIRE)
    resident_memory_ledger: ResidentMemoryLedger | None = None
    replay_clocks: OriginReplayClocks | None = field(default=None, repr=False)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        fields = WireExportBundle.wire_fields(self, encode)
        if self.replay_clocks is not None:
            fields["replay_clocks"] = self.replay_clocks.to_dict()
        return fields


def prepare_origin_reports(receipt: OriginReceipt) -> OriginReceipt:
    """Return the finalized neutral receipt through the staged SDK entry point."""
    return receipt


def _lookup_transport(obligations: _Transport, occurrence: OpOccurrence) -> _Transport | None:
    result: _Transport | None = lookup_step_transport_obligation(obligations, occurrence)
    return result


def _issued_origin_work(row: OperatorSequenceRow | None) -> ResourceWorkTerms | None:
    if isinstance(row, OriginStepRow):
        return row.evaluated_kernel.issued_work.value_or(row.physical_kernel.declared_work)
    if row is not None and row.op_spec.present:
        return _slot_value(row.op_spec.value.execution.lowering.resource_work)
    return None


def _occurrence_work(
    rows: Sequence[OperatorExportRow], step: StepEvaluation,
) -> tuple[OccurrenceWork, ...]:
    by_occurrence = {op.occurrence: op for op in step.operators}
    work = []
    for row in rows:
        execution = by_occurrence[row.occurrence]
        spec = _slot_value(row.op_spec)
        token_work = spec.execution.token_work if spec is not None else None
        issued = _issued_origin_work(execution)
        work_bytes = (execution.evaluated_kernel.hbm_total_bytes
                      if isinstance(execution, OriginStepRow) else None)
        wave = _slot_value(execution.wave)
        work.append(OccurrenceWork(
            occurrence=row.occurrence, flops=row.flops, hbm_bytes=row.hbm_total_bytes,
            link_payload_bytes=row.link_bytes,
            work_bytes=Metric.present(work_bytes) if work_bytes is not None else Metric.unobserved(),
            issued_cube_ops=_numeric_metric(sum(amount for _, amount in issued.aic_flops) if issued is not None
                                            else _slot_value(token_work.issued_flops) if token_work else None),
            issued_vector_ops=_numeric_metric(issued.total_aiv_ops if issued is not None else None),
            t_compute_us=Metric.unobserved(),
            t_memory_us=(Metric.unobserved() if (raw_t_memory_us := wave.memory_ms * US_PER_MS) is None else Metric.present(raw_t_memory_us)) if wave is not None else (Metric.unobserved()),
            t_comm_us=(Metric.unobserved() if (raw_t_comm_us := wave.communication_ms * US_PER_MS) is None else Metric.present(raw_t_comm_us)) if wave is not None else (Metric.unobserved()),
            t_launch_us=Metric.unobserved(),
            predicted_duration_us=row.dur_us, exposed_us=row.exposed_dur_us,
            hidden_us=row.dur_us - row.exposed_dur_us,
        ))
    return tuple(work)


def _utilization(
    work: int | float, capacity: float | None, unit: str, missing: str,
) -> FractionMetric:
    return FractionMetric(
        numerator=work, denominator=capacity, unit=unit,
        value=work / capacity if capacity else None,
        unavailable=None if capacity else missing,
    )


def _project_fraction(ratio: float | None, duration_ns: int, missing: str) -> FractionMetric:
    if ratio is None or duration_ns <= 0:
        return FractionMetric(numerator=0, denominator=None, unit="ns", value=None, unavailable=missing)
    return FractionMetric(
        numerator=ratio * duration_ns, denominator=float(duration_ns), unit="ns",
        value=ratio, unavailable=None,
    )


def _physical_bound(
    graph_id: str, scope: str, duration_ns: int, lower_ns: int | None,
) -> PhysicalBound:
    gap = duration_ns - lower_ns if lower_ns is not None else None
    return PhysicalBound(
        graph_sha256=graph_id, scope=scope, dispatch="ideal_zero",
        unavailable="missing_physical_witness" if lower_ns is None else None,
        lower_ns=float(lower_ns) if lower_ns is not None else None,
        feasible_ns=float(duration_ns),
        gap_ns=float(gap) if gap is not None else None,
        headroom=gap / duration_ns if gap is not None and duration_ns else None,
        residual_ns=None, proof_id=None,
    )


def _directed_links(
    transport: _Transport | None, window: Interval,
) -> tuple[LinkUtil, ...]:
    if transport is None:
        return ()
    receipt = transport.get("receipt")
    if not isinstance(receipt, Mapping):
        receipt = transport.get("obligations")
    resources = (receipt if isinstance(receipt, Mapping) else transport).get("resources")
    if not isinstance(resources, Mapping):
        return ()
    links = []
    for link_id, resource in sorted(resources.items()):
        if not isinstance(resource, Mapping) or resource.get("kind") != "pair":
            continue
        src, arrow, dst = link_id.rsplit(":", 1)[-1].partition(">")
        if not arrow or not (src.isdigit() and dst.isdigit()):
            continue
        declared_bytes = resource["wire_bytes"]
        if not isinstance(declared_bytes, (int, float)):
            raise ModelingError("origin_directed_link_wire_bytes_invalid")
        wire_bytes = round(declared_bytes)
        capacity = _number(resource["physical_capacity_bytes_per_ms"], "physical_capacity_bytes_per_ms") * (window.end_ns - window.begin_ns) / NS_PER_MS
        links.append(LinkUtil(
            link_id=link_id, src=src, dst=dst, window=window, wire_bytes=wire_bytes,
            utilization=_utilization(wire_bytes, capacity, "byte", "missing_directed_link_supply"),
        ))
    return tuple(links)


def _occurrence_metrics(
    row: OperatorExportRow, graph_id: str, case: Case, supply_id: str,
    transport: _Transport | None, execution: OperatorSequenceRow | None,
) -> OpEvalMetrics:
    occ = row.occurrence
    die = _resolve_die_for_occ(case, occ)
    duration = row.dur_ns
    begin = round(row.start_us * NS_PER_US)
    hbm_r, hbm_w = round(row.hbm_read_bytes), round(row.hbm_write_bytes)
    owners = (str(die.rank),) if die is not None and occ.rank.present else ()
    lower = row.l_star_ns if owners and 0 < row.l_star_ns <= duration else None
    window = Interval(begin_ns=begin, end_ns=begin + duration)
    spec = _slot_value(row.op_spec)
    token_work = spec.execution.token_work if spec is not None else None
    useful_cube = token_work.logical_flops.value_or(row.flops) if token_work is not None else row.flops
    issued = _issued_origin_work(execution)
    issued_cube = (
        sum(amount for _, amount in issued.aic_flops) if issued is not None
        else token_work.issued_flops.value_or(0.0) if token_work is not None else 0.0
    )
    issued_vector = issued.total_aiv_ops if issued is not None else 0.0

    def utilization(metric: Metric[float], missing: str) -> FractionMetric:
        ratio = metric.value / _PERCENT if metric.status == "present" else None
        return _project_fraction(ratio, duration, missing)

    mbu = utilization(row.mbu_pct, "missing_bus_supply")
    return OpEvalMetrics(
        occurrence_id=f"r{occ.replica}:s{occ.stage}:d{occ.rank.value if occ.rank.present else None}:{occ.op_id}",
        eligible_owners=owners, supply_id=supply_id, evidence_kind="engine_occurrence",
        window=window,
        duration_ns=duration, exposed_ns=row.exposed_ns,
        hidden_ns=duration - row.exposed_ns,
        useful_cube_ops=round(useful_cube), issued_cube_ops=round(issued_cube),
        useful_vector_ops=round(row.vector_ops), issued_vector_ops=round(issued_vector),
        hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w,
        cube_mfu=utilization(row.mfu_pct, "missing_owner_or_cube_rate"),
        vector_util=utilization(row.vec_mfu_pct, "missing_issued_vector_service"),
        read_mbu=utilization(row.read_mbu_pct, "missing_read_supply"),
        write_mbu=utilization(row.write_mbu_pct, "missing_write_supply"),
        total_mbu=mbu, two_row_mbu=mbu,
        directed_link_util=_directed_links(transport, window), logical_link_payload_bytes=round(row.link_bytes),
        cube_vector_overlap=(),
        overlap_ratio=_utilization(0, None, "eligible_die_window_ns", "missing_pipe_intervals"),
        bound=_physical_bound(graph_id, "current_op", duration, lower),
    )


def _evaluation_receipt(
    bundle: ExportBundle, rows: Sequence[OperatorExportRow], step: StepEvaluation, case: Case,
    final_stage: StageReceipt | None,
) -> EvaluationReceipt | None:
    if bundle.step_span_ns <= 0:
        return None
    supply_id = step.primitive_table_digest
    transport = {
        op.occurrence: _slot_value(op.transport_obligations) or _lookup_transport(step.transport_obligations, op.occurrence)
        for op in step.operators
    }
    execution_by_occurrence = {op.occurrence: op for op in step.operators}
    occurrences = tuple(_occurrence_metrics(
        row, step.graph_id, case, supply_id, transport.get(row.occurrence),
        execution_by_occurrence.get(row.occurrence),
    ) for row in rows if row.dur_ns)
    step_duration = bundle.step_span_ns
    read = sum(row.hbm_read_bytes for row in occurrences)
    write = sum(row.hbm_write_bytes for row in occurrences)
    flops = sum(row.useful_cube_ops for row in occurrences)
    summary = step.evaluated_origin.summary if isinstance(step, OriginStepEvaluation) else None
    missing = "missing_eligible_owner_windows"
    mbu = _project_fraction(summary.mbu if summary is not None else None, step_duration, missing)
    bound_scope = "current_op"
    signed_lower = None
    if summary is not None:
        receipt_lower = round(summary.l_star_step_us * NS_PER_US)
        if 0 < receipt_lower <= step_duration:
            signed_lower = receipt_lower
    elif (
        final_stage is not None and final_stage.l_star_valid and 0 < final_stage.l_star_ns <= step_duration
        and final_stage.step_eval.present and final_stage.step_eval.value is step and final_stage.span_ns == step_duration
    ):
        signed_lower = final_stage.l_star_ns
        bound_scope = str(final_stage.bound_scope)
    step_metrics = OpEvalMetrics(
        occurrence_id="step", eligible_owners=tuple(sorted({
            owner for row in occurrences for owner in row.eligible_owners
        })), supply_id=supply_id, evidence_kind="engine_step",
        window=Interval(begin_ns=0, end_ns=step_duration),
        duration_ns=step_duration, exposed_ns=step_duration - bundle.idle_or_wait_ns, hidden_ns=0,
        useful_cube_ops=flops, issued_cube_ops=sum(row.issued_cube_ops for row in occurrences),
        useful_vector_ops=sum(row.useful_vector_ops for row in occurrences),
        issued_vector_ops=sum(row.issued_vector_ops for row in occurrences),
        hbm_read_bytes=read, hbm_write_bytes=write,
        cube_mfu=_project_fraction(summary.mfu if summary is not None else None, step_duration, missing),
        vector_util=_project_fraction(summary.vec_mfu if summary is not None else None, step_duration, missing),
        read_mbu=_project_fraction(summary.read_mbu if summary is not None else None, step_duration, missing),
        write_mbu=_project_fraction(summary.write_mbu if summary is not None else None, step_duration, missing),
        total_mbu=mbu, two_row_mbu=mbu,
        directed_link_util=(), logical_link_payload_bytes=sum(row.logical_link_payload_bytes for row in occurrences),
        cube_vector_overlap=(),
        overlap_ratio=_utilization(0, None, "eligible_die_window_ns", "missing_pipe_intervals"),
        bound=_physical_bound(step.graph_id, bound_scope, step_duration, signed_lower),
    )
    return EvaluationReceipt(
        graph_sha256=step.graph_id, cohort_id=bundle.case_digest,
        occurrence_metrics=occurrences, layer_metrics=(),
        phase_metrics=(replace(step_metrics, occurrence_id=step.request.phase),),
        step_metrics=step_metrics, memory_peaks=(), service=None, bench_case_ids=(),
    )


def _resolve_case_stack_track(parsed: Case) -> str:
    """Project the resolved runtime stack track (including ``raw_eager=True``) onto canonical StackTrack."""
    ep = _runtime_record(parsed, "execution_policy")
    sp = _runtime_record(parsed, "single_spine")
    return str(
        sp.get("stack_track")
        or declared_field(parsed.runtime.metadata, "feature_track").value_or("")
        or ("eager" if (bool(declared_field(parsed.runtime.metadata, "raw_eager").value_or(False)) or bool(ep.get("raw_eager"))) else "")
    ).strip()


def _format_layer_range(indices: Sequence[int]) -> str:
    if not indices:
        return ""
    ordered = sorted(set(int(x) for x in indices))
    if len(ordered) == 1:
        return f"L{ordered[0]}"
    if len(ordered) <= MAX_EXPLICIT_LAYER_LABELS:
        return ", ".join(f"L{x}" for x in ordered)
    diffs = {b - a for a, b in zip(ordered[:-1], ordered[1:], strict=True)}
    if len(diffs) == 1:
        step = next(iter(diffs))
        if step == 1:
            return f"L{ordered[0]}..L{ordered[-1]}"
        return f"L{ordered[0]}, L{ordered[1]}, ..., L{ordered[-1]}"
    return f"L{ordered[0]}..L{ordered[-1]} ({len(ordered)}L)"


def _describe_layer_plan(lp: LayerPlan) -> tuple[str, str]:
    attn = str(lp.attention).lower()
    ffn = str(lp.ffn).lower()
    indexer = bool(lp.indexer)
    gated_mla = bool(lp.mla_output_gate)
    latent_moe = int(lp.expert_latent_size or 0) > 0
    engram = bool(lp.engram)
    window = int(lp.window or 0)

    if attn == "kda":
        attn_full, attn_short = "KDA", "KDA"
    elif attn == "gdn":
        attn_full, attn_short = "GDN", "GDN"
    elif attn in {"mla", "mla_dsa", "dsa"}:
        if gated_mla and indexer:
            attn_full, attn_short = "Gated-DSA (MLA + Lightning Indexer)", "Gated-DSA"
        elif gated_mla:
            attn_full, attn_short = "Gated-MLA", "Gated-MLA"
        elif indexer:
            attn_full, attn_short = "MLA + DSA (Lightning Indexer)", "MLA+DSA"
        else:
            attn_full, attn_short = "MLA", "MLA"
    elif window > 0 or attn == "swa":
        attn_full, attn_short = f"SWA (W={window})", "SWA"
    else:
        attn_full = attn.upper() + (" + Sparse Indexer" if indexer else "")
        attn_short = attn.upper() + ("+LI" if indexer else "")

    if ffn == "moe":
        ffn_full = "Latent MoE" if latent_moe else "MoE"
        ffn_short = "LatentMoE" if latent_moe else "MoE"
    else:
        ffn_full, ffn_short = "Dense MLP", "Dense"

    suffix = " + Engram/PLE" if engram else ""
    short_suf = "+Engram" if engram else ""
    return f"{attn_full} + {ffn_full}{suffix}", f"{attn_short}+{ffn_short}{short_suf}"


def _origin_speculative_method(case: Case) -> str:
    method = declared_field(case.runtime.metadata, "spec_method").value_or("")
    mode = declared_field(case.runtime.metadata, "draft_mode").value_or("")
    aliases = {"eagle": "eagle3", "ngram_gpu": "ngram", "verify": "dspark",
               "draft_verify": "dspark", "draft": "mtp", "mtp_dspark": "dspark"}
    for value in (method, mode):
        if isinstance(value, str) and (name := value.strip().lower()):
            return aliases.get(name) or name
    if case.model.auxiliary.present:
        aux = case.model.auxiliary.value
        if aux.mtp.present:
            name = aux.mtp.value.kind
            return aliases.get(name) or name
        if aux.dspark.present:
            return "dspark"
    return "mtp"


def _speculative_label(method: str) -> str:
    labels = {
        "mtp": "MTP", "dspark": "DSpark", "eagle3": "EAGLE3", "ngram": "NGram",
        "dflash": "DFlash", "dflash2": "DFlash2", "draft_model": "Draft Model", "none": "None",
    }
    return labels.get(method) or method


def _discover_model_archetypes(
    case: Case, *, include_draft: bool,
) -> tuple[
    tuple[LayerArchetypeSpec, ...],
    tuple[TraceScheduleEntry, ...],
    dict[int, LayerPlan],
    int,
    int,
]:
    cohort_plan = discover_layer_cohorts(case)
    archetypes: list[LayerArchetypeSpec] = [
        LayerArchetypeSpec(
            "target_embed", "target", "Target Embedding & Pre-Process (×1)", "Embed",
            1, (), "Pre", EMPTY_SLOT,
        ),
    ]
    rep_lp_by_idx: dict[int, LayerPlan] = {}
    arch_id_by_full_layer: dict[int, tuple[str, str]] = {}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for cohort in cohort_plan.cohorts:
        idx = cohort.cohort_index
        rep = cohort.representative_plan
        rep_lp_by_idx[cohort.representative_layer] = rep
        full_desc, short_lbl = _describe_layer_plan(rep)
        indices = cohort.layer_indices
        range_txt = _format_layer_range(indices)
        tag = letters[idx] if idx < len(letters) else str(idx)
        layer_prefix = f"Layer {indices[0]}: " if len(indices) == 1 else ""
        arch_id = f"target_arch_{idx}"
        archetypes.append(LayerArchetypeSpec(
            arch_id, "target",
            f"Target Archetype {tag} — {layer_prefix}{full_desc} (×{len(indices)}, {range_txt})",
            short_lbl, len(indices), indices, range_txt, EMPTY_SLOT if cohort.representative_layer is None else Slot.of(cohort.representative_layer),
        ))
        for full_idx in indices:
            arch_id_by_full_layer[full_idx] = (arch_id, short_lbl)

    archetypes.append(LayerArchetypeSpec(
        "target_tail", "target", "Target Final Norm & LM Head / Spec Verify (×1)",
        "LMHead/Verify", 1, (), "Post", EMPTY_SLOT,
    ))

    aux = _slot_value(case.model.auxiliary)
    dspark = _slot_value(aux.dspark) if aux is not None else None
    mtp_spec = _slot_value(aux.mtp) if aux is not None else None
    draft_layers = 0
    method = _origin_speculative_method(case)
    mode = declared_field(case.runtime.metadata, "draft_mode").value_or("")
    block = (mode in ("dspark", "verify", "draft_verify") if isinstance(mode, str) and mode
             else method in {"dspark", "dflash", "dflash2"})
    draft_label = _speculative_label("dspark" if block and method == "mtp" else method)
    d_spec = (dspark or mtp_spec) if block else mtp_spec
    if method in {"none", "ngram", "custom"}:
        d_spec = None
    if include_draft and d_spec is not None:
        draft_layers = max(1, int(d_spec.layers or 1))
        d_desc = "MLA + Dense FFN" if str(d_spec.attention_kind).lower() == "mla" else "Draft Decoder"
        d_rng = f"L0..L{draft_layers - 1}" if draft_layers > 1 else "L0"
        d_idx_t = tuple(range(draft_layers))
        archetypes.extend([
            LayerArchetypeSpec("draft_pre", "draft", f"Draft [{draft_label}] — Context Feature Prep (×1)", f"Draft[{draft_label}]-Prep", 1, (), "Pre", EMPTY_SLOT),
            LayerArchetypeSpec("draft_context_kv", "draft", f"Draft [{draft_label}] — Context KV Prolog (×{draft_layers})", f"Draft[{draft_label}]-CtxKV", draft_layers, d_idx_t, d_rng, Slot.of(0)),
            LayerArchetypeSpec("draft_arch_0", "draft", f"Draft [{draft_label}] — Parallel Block Draft Layer: {d_desc} (×{draft_layers})", f"Draft[{draft_label}]-Layer", draft_layers, d_idx_t, d_rng, Slot.of(0)),
            LayerArchetypeSpec("draft_tail", "draft", f"Draft [{draft_label}] — Final Norm, Logits & Markov Head (×1)", f"Draft[{draft_label}]-Head", 1, (), "Post", EMPTY_SLOT),
        ])

    schedule: list[TraceScheduleEntry] = [
        TraceScheduleEntry("target_embed", "target", "Target Embedding & Pre-Process", EMPTY_SLOT),
    ]
    for lp in case.model.layer_plans:
        a_id, short_lbl = arch_id_by_full_layer[int(lp.index)]
        schedule.append(TraceScheduleEntry(a_id, "target", f"Layer {lp.index} [{short_lbl}]", Slot.of(int(lp.index))))
    schedule.append(TraceScheduleEntry("target_tail", "target", "Target Final Norm & LM Head / Verify", EMPTY_SLOT))
    if draft_layers > 0:
        schedule.append(TraceScheduleEntry("draft_pre", "draft", f"Draft [{draft_label}] Feature Prep", EMPTY_SLOT))
        for d_idx in range(draft_layers):
            schedule.append(TraceScheduleEntry("draft_context_kv", "draft", f"Draft [{draft_label}] Context KV L{d_idx}", EMPTY_SLOT if d_idx is None else Slot.of(d_idx)))
        for d_idx in range(draft_layers):
            schedule.append(TraceScheduleEntry("draft_arch_0", "draft", f"Draft [{draft_label}] Block Layer L{d_idx}", EMPTY_SLOT if d_idx is None else Slot.of(d_idx)))
        schedule.append(TraceScheduleEntry("draft_tail", "draft", f"Draft [{draft_label}] Logits & Markov", EMPTY_SLOT))

    return tuple(archetypes), tuple(schedule), rep_lp_by_idx, len(case.model.layer_plans), draft_layers


_HOST_RC_PIPE_PREFIX = "host_rc:"
_HOST_SOLO_H2D_PREFIX = "host_solo:h2d"
_HOST_SOLO_D2H_PREFIX = "host_solo:d2h"
_HBM_READ_WORK_KEYS = frozenset({"hbm:r", "hbm_r", "hbm:ctr_r", "hbm_read", "hbm_bus_r"})
_HBM_WRITE_WORK_KEYS = frozenset({"hbm:w", "hbm_w", "hbm:ctr_w", "hbm_write", "hbm_bus_w"})


class _StagePeaks(TypedDict):
    die: Device
    default_dtype: str
    vector_peak_ops_per_s: float
    hbm_peak_bytes_per_s: float
    mte2_peak_bytes_per_s: float
    mte3_peak_bytes_per_s: float
    fixpipe_peak_bytes_per_s: float
    link_peak_bytes_per_s: float
    hbm_read_bytes_per_s: float
    hbm_write_bytes_per_s: float
    hbm_rw_alpha: float
    h2d_physical_ceiling_bps: float
    d2h_physical_ceiling_bps: float
    h2d_rc_physical_ceiling_bps: float
    d2h_rc_physical_ceiling_bps: float
    h2d_service_bps: float | None
    d2h_service_bps: float | None
    h2d_source: str
    d2h_source: str


def _host_rate(value: PlainJsonValue, key: str) -> float | None:
    return _number(value, key) if value is not None else None


def _resolve_host_physical_rates(machine: Hardware) -> dict[str, PlainJsonValue]:
    """Resolve SKU physical die and root-complex host DMA ceilings separately from service rates."""
    host_rates = {key: plain_json_value(value) for key, value in resolve_sku_host_dma_rates(machine).items()}
    out = dict(host_rates)
    for direction in VALID_HOST_DIRECTIONS:
        phys_key = f"{direction}_physical_ceiling_bps"
        svc_key = f"{direction}_service_bps"
        rc_key = f"{direction}_rc_physical_ceiling_bps"
        rc_src = str(host_rates.get(f"{direction}_rc_physical_ceiling_source") or "")
        phys_cands = [
            rate
            for key in (phys_key, svc_key)
            if (rate := _host_rate(host_rates.get(key), key)) is not None and rate > 0.0
        ]
        solo = machine.host_solo_bw_gbps(direction)
        if solo.present:
            phys_cands.append(solo.value * BYTES_PER_GB)
        out[phys_key] = max(phys_cands) if phys_cands else 0.0
        if rc_src == "explicit_transfer_channel_node_peak" and host_rates.get(rc_key):
            out[rc_key] = _number(host_rates[rc_key], rc_key)
        else:
            rc = _number(host_rates.get(rc_key) or 0.0, rc_key)
            rc_cands = [rc] if rc > 0.0 else []
            rc_gbps = machine.host_root_complex_ceiling_gbps(direction)
            if rc_gbps.present:
                rc_cands.append(rc_gbps.value * BYTES_PER_GB)
            out[rc_key] = max(rc_cands) if rc_cands else 0.0
    return out


def _peak_number(
    peaks: Mapping[str, Device | float | str | tuple[Device, ...] | Mapping[str, float]],
    key: str,
) -> float:
    value = peaks[key]
    if isinstance(value, (float, int)):
        return value
    raise ModelingError(f"origin_peak_number_expected:{key}")


def _die_peaks_for_stage(case: Case, stage: int, replica: int = 0) -> _StagePeaks:
    peaks: Mapping[str, Device | float | str | tuple[Device, ...] | Mapping[str, float]] = extract_hardware_peaks(
        case, stage=stage, replica=replica,
    )
    die = peaks["die"]
    if not isinstance(die, Device):
        raise ModelingError("origin_hardware_peaks_die_required")
    dpath = datapath_for_die(die)
    hbm_peak = _peak_number(peaks, "hbm_peak_bytes_per_s")
    hbm_read = dpath.hbm_read_bytes_per_s.value_or(hbm_peak)
    hbm_write = dpath.hbm_write_bytes_per_s.value_or(hbm_peak)
    host_rates = _resolve_host_physical_rates(case.machine)
    return {
        "die": die,
        "default_dtype": str(peaks["default_dtype"]),
        "vector_peak_ops_per_s": _peak_number(peaks, "vector_peak_ops_per_s"),
        "hbm_peak_bytes_per_s": hbm_peak,
        "mte2_peak_bytes_per_s": _peak_number(peaks, "mte2_peak_bytes_per_s"),
        "mte3_peak_bytes_per_s": _peak_number(peaks, "mte3_peak_bytes_per_s"),
        "fixpipe_peak_bytes_per_s": _peak_number(peaks, "fixpipe_peak_bytes_per_s"),
        "link_peak_bytes_per_s": _peak_number(peaks, "link_peak_bytes_per_s"),
        "hbm_read_bytes_per_s": hbm_read,
        "hbm_write_bytes_per_s": hbm_write,
        "hbm_rw_alpha": float(dpath.hbm_rw_alpha),
        "h2d_physical_ceiling_bps": _number(host_rates["h2d_physical_ceiling_bps"], "h2d_physical_ceiling_bps"),
        "d2h_physical_ceiling_bps": _number(host_rates["d2h_physical_ceiling_bps"], "d2h_physical_ceiling_bps"),
        "h2d_rc_physical_ceiling_bps": _number(host_rates["h2d_rc_physical_ceiling_bps"], "h2d_rc_physical_ceiling_bps"),
        "d2h_rc_physical_ceiling_bps": _number(host_rates["d2h_rc_physical_ceiling_bps"], "d2h_rc_physical_ceiling_bps"),
        "h2d_service_bps": _host_rate(host_rates.get("h2d_service_bps"), "h2d_service_bps"),
        "h2d_source": str(host_rates.get("h2d_source") or ""),
        "d2h_service_bps": _host_rate(host_rates.get("d2h_service_bps"), "d2h_service_bps"),
        "d2h_source": str(host_rates.get("d2h_source") or ""),
    }


_NON_MATRIX_OUTPUT_DTYPES: frozenset[str] = frozenset({
    "int32", "int64", "int16",
    "uint32", "uint64", "uint16", "uint8",
    "s32", "s16", "u32", "u16", "u8",
    "bool",
})


def _normalize_matrix_flops(
    matrix_flops: Mapping[str, float] | Sequence[tuple[str, float]] | None,
) -> tuple[tuple[str, float], ...]:
    if not matrix_flops:
        return ()
    items = matrix_flops.items() if isinstance(matrix_flops, Mapping) else matrix_flops
    return tuple((str(dt), float(f)) for dt, f in items if float(f) > 0.0)


def _die_cube_peak_rate(die: Device, dtype: str, default_dtype: str = "") -> float:
    tok = str(dtype or default_dtype or "").strip().lower()
    if not tok:
        raise ModelingError("missing_cube_peak_dtype")
    return float(die.peak(tok))


def _coupled_hbm_demands_ns(
    hbm_read: float,
    hbm_write: float,
    hbm_r_rate: float,
    hbm_w_rate: float,
    alpha: float,
) -> tuple[int, int]:
    if hbm_read > 0.0 and hbm_r_rate <= 0.0:
        raise ModelingError("physical_capacity_missing:hbm_read")
    if hbm_write > 0.0 and hbm_w_rate <= 0.0:
        raise ModelingError("physical_capacity_missing:hbm_write")
    t_r_frac = (
        Fraction(hbm_read) * NS_PER_SECOND / Fraction(hbm_r_rate)
        if (hbm_read > 0.0 and hbm_r_rate > 0.0) else Fraction(0)
    )
    t_w_frac = (
        Fraction(hbm_write) * NS_PER_SECOND / Fraction(hbm_w_rate)
        if (hbm_write > 0.0 and hbm_w_rate > 0.0) else Fraction(0)
    )
    alpha_frac = Fraction(alpha)
    coupled_r = t_r_frac + alpha_frac * t_w_frac
    coupled_w = t_w_frac + alpha_frac * t_r_frac
    return (
        inward_floor_ns(coupled_r) if coupled_r > 0 else 0,
        inward_floor_ns(coupled_w) if coupled_w > 0 else 0,
    )


def _replay_resource_demands_ns(
    *, flops: float, vector_ops: float, hbm_read: float, hbm_write: float,
    link_bytes: float, dtype: str, peaks: _StagePeaks,
    matrix_flops: Mapping[str, float] | Sequence[tuple[str, float]] = (),
    transport_bound_ms: float | None = None,
    transport_obligations: _Transport | None = None,
    h2d_bytes: float = 0.0,
    d2h_bytes: float = 0.0,
) -> tuple[dict[str, int], float]:
    default_dt = str(peaks.get("default_dtype") or "").strip()
    die = peaks["die"]
    vec_rate = float(peaks["vector_peak_ops_per_s"] or 0.0)
    hbm_r_rate = float(peaks["hbm_read_bytes_per_s"] or 0.0)
    hbm_w_rate = float(peaks["hbm_write_bytes_per_s"] or 0.0)
    link_rate = float(peaks["link_peak_bytes_per_s"] or 0.0)
    h2d_rate = float(peaks.get("h2d_physical_ceiling_bps", 0.0) or 0.0)
    d2h_rate = float(peaks.get("d2h_physical_ceiling_bps", 0.0) or 0.0)
    alpha = float(peaks.get("hbm_rw_alpha", 0.0) or 0.0)

    def _demand_ns(resource: str, work: float, rate: float) -> int:
        if work <= 0.0:
            return 0
        if rate <= 0.0:
            raise ModelingError(f"physical_capacity_missing:{resource}")
        return inward_floor_ns(Fraction(work) * NS_PER_SECOND / Fraction(rate))

    valid_pairs = _normalize_matrix_flops(matrix_flops)
    if valid_pairs:
        cube_frac = Fraction(0)
        total_mf = 0.0
        cube_rate = 0.0
        for dt, mf in valid_pairs:
            rate = _die_cube_peak_rate(die, dt, default_dt)
            if rate <= 0.0:
                raise ModelingError(f"physical_capacity_missing:cube:{dt}")
            cube_frac += Fraction(mf) * NS_PER_SECOND / Fraction(rate)
            total_mf += mf
        cube_ns = inward_floor_ns(cube_frac) if cube_frac > 0 else 0
        if total_mf > 0.0 and cube_frac > 0:
            cube_rate = float(Fraction(total_mf) * NS_PER_SECOND / cube_frac)
        elif default_dt:
            cube_rate = _die_cube_peak_rate(die, default_dt, "")
    elif flops > 0.0:
        eff_dtype = str(dtype or "").strip().lower()
        cube_dtype = default_dt if (eff_dtype in _NON_MATRIX_OUTPUT_DTYPES and default_dt) else dtype
        cube_rate = _die_cube_peak_rate(die, cube_dtype, default_dt)
        cube_ns = _demand_ns("cube", flops, cube_rate)
    else:
        cube_rate = _die_cube_peak_rate(die, default_dt, "") if default_dt else 0.0
        cube_ns = 0

    hbm_r_ns, hbm_w_ns = _coupled_hbm_demands_ns(hbm_read, hbm_write, hbm_r_rate, hbm_w_rate, alpha)
    if transport_bound_ms is None and transport_obligations is not None:
        resolved = occurrence_transport_bound_ms(transport_obligations)
        if resolved is None and link_bytes > 0:
            raise ModelingError("physical_transport_bound_unresolved")
        transport_bound_ms = resolved[0] if resolved is not None else None
    if transport_bound_ms is not None:
        if transport_bound_ms <= 0.0 and link_bytes > 0.0:
            raise ModelingError("physical_transport_bound_nonpositive")
        link_ns = inward_floor_ns(Fraction(transport_bound_ms) * NS_PER_MS)
    else:
        link_ns = _demand_ns("link", link_bytes, link_rate)
    return {
        "cube": cube_ns,
        "vector": _demand_ns("vector", vector_ops, vec_rate),
        "hbm_read": hbm_r_ns,
        "hbm_write": hbm_w_ns,
        "h2d": _demand_ns("host_h2d", h2d_bytes, h2d_rate),
        "d2h": _demand_ns("host_d2h", d2h_bytes, d2h_rate),
        CERT_FABRIC_RESOURCE_NAME: link_ns,
    }, cube_rate


def _bound_time(item: tuple[str, float]) -> float:
    return item[1]


def _classify_dominant_bound(
    demands_ns: Mapping[str, int], dur_us: float, link_bytes: float,
) -> tuple[str, float | None]:
    d_cube = int(demands_ns.get("cube", 0))
    d_vec = int(demands_ns.get("vector", 0))
    d_hbm_r = int(demands_ns.get("hbm_read", 0))
    d_hbm_w = int(demands_ns.get("hbm_write", 0))
    d_link = int(demands_ns.get(CERT_FABRIC_RESOURCE_NAME, 0))
    d_host = max(int(demands_ns.get("h2d", 0)), int(demands_ns.get("d2h", 0)))
    t_cube = float(d_cube) / NS_PER_US
    t_vec = float(d_vec) / NS_PER_US
    t_mem = float(max(d_hbm_r, d_hbm_w)) / NS_PER_US
    t_link = float(d_link) / NS_PER_US
    t_host = float(d_host) / NS_PER_US
    best_work = max(t_cube, t_vec, t_mem, t_link, t_host)
    eff = min(1.0, best_work / dur_us) if dur_us > 0.0 and best_work > 0.0 else None
    if t_host > 0.0 and t_host >= max(t_cube, t_vec, t_mem, t_link):
        return "host_h2d_bound", eff
    if (link_bytes > 0.0 or t_link > 0.0) and t_link >= max(t_cube, t_vec, t_mem, t_host):
        return "link_bound", eff
    if dur_us > 0.0 and dur_us <= LAUNCH_BOUND_SHORT_US and best_work < dur_us * LAUNCH_BOUND_WORK_SHARE:
        return "launch_bound", eff
    if best_work <= 0.0:
        return "launch_bound", eff
    pairs = (
        ("memory_bound", t_mem), ("cube_bound", t_cube),
        ("vector_bound", t_vec), ("link_bound", t_link), ("host_h2d_bound", t_host),
    )
    return max(pairs, key=_bound_time)[0], eff


def _range_obligation(declaration: RegionTensorObligation) -> TensorRangeObligation:
    return TensorRangeObligation(
        die=declaration.die,
        allocation_id=declaration.allocation_id.value,
        tensor_version=declaration.tensor_version,
        ranges=tuple((item.start, item.stop) for item in declaration.ranges),
        address_runs=tuple(AddressRun(run.base_byte, run.rows, run.row_bytes, run.stride_bytes)
                           for run in declaration.address_runs),
        initial_residency=declaration.initial_residency.value_or("hbm_cold"),
        required_final_visibility=declaration.required_final_visibility.value_or("device"),
    )


def _extract_spec_directional_hbm(
    spec: OpSpec | None,
) -> tuple[tuple[TensorRangeObligation, ...], tuple[TensorRangeObligation, ...]]:
    if spec is None or not isinstance(spec.execution.memory, ReplayMemoryContract):
        return (), ()
    memory = spec.execution.memory
    return (tuple(map(_range_obligation, memory.reads)), tuple(map(_range_obligation, memory.writes)))


def _union_directional_hbm_by_die(
    read_obs: Sequence[TensorRangeObligation],
    write_obs: Sequence[TensorRangeObligation],
    access_records: Sequence[DirectionalAccessRecord] = (),
    *,
    sector_bytes: int = DEFAULT_SECTOR_BYTES,
    compose_visibility: bool = False,
) -> dict[int, tuple[int, int]]:
    """Exact per-die directional sector-interval union (``2x same 128B = 128B`` vs ``2x disjoint = 256B``)."""
    eff_reads: Sequence[TensorRangeObligation] = read_obs
    eff_writes: Sequence[TensorRangeObligation] = write_obs
    if compose_visibility and (read_obs or write_obs):
        summary = FusedRegionSummary(
            tier="K1",
            region_id="export_step_hbm",
            op_ids=(),
            semantic_work=(),
            issued_cube_flops_by_dtype=(),
            vector_ops_by_pipe=(),
            comm_wire_bytes_by_link=(),
            stars_launch_count=0,
            aicpu_metadata_ms=Fraction(),
            sram_peaks_bytes=(),
            spec=EMPTY_SLOT,
        ).with_obligations(tuple(read_obs), tuple(write_obs))
        eff_reads, eff_writes = compose_step_obligations((summary,))

    read_cov: dict[tuple[int, str, int], SectorCoverage] = {}
    write_cov: dict[tuple[int, str, int], SectorCoverage] = {}

    def _merge(bucket: dict[tuple[int, str, int], SectorCoverage], key: tuple[int, str, int], cov: SectorCoverage) -> None:
        if cov.empty:
            return
        prev = bucket.get(key)
        bucket[key] = cov if prev is None else prev.union(cov)

    for ob in eff_reads:
        key = (int(ob.die), str(ob.allocation_id), int(ob.tensor_version))
        _merge(read_cov, key, _coverage_from_geometry(ob.ranges, ob.address_runs, (), sector_bytes))
    for ob in eff_writes:
        key = (int(ob.die), str(ob.allocation_id), int(ob.tensor_version))
        _merge(write_cov, key, _coverage_from_geometry(ob.ranges, ob.address_runs, (), sector_bytes))

    for record in access_records:
        coverage = record.coverage_at_sector(Slot.of(sector_bytes))
        _merge(read_cov if record.direction == "read" else write_cov, record.identity, coverage)

    totals: dict[int, list[int]] = {}
    for (die, _, _), cov in read_cov.items():
        totals.setdefault(die, [0, 0])[0] += cov.measure_bytes()
    for (die, _, _), cov in write_cov.items():
        totals.setdefault(die, [0, 0])[1] += cov.measure_bytes()
    return {die: (vals[0], vals[1]) for die, vals in totals.items()}


def _extract_op_host_transfer_bytes(
    spec: OpSpec | None,
    work_items: Sequence[WorkItem] = (),
) -> tuple[float, float]:
    """Extract per-op ``(h2d_bytes, d2h_bytes)`` for ``HostStaging`` and KV offload ops."""
    h2d = 0.0
    d2h = 0.0
    if spec is not None:
        work = spec.execution.lowering.resource_work
        if work.present:
            for term in work.value.extended:
                if term.pipe == "h2d_dma":
                    h2d = max(h2d, term.amount)
                elif term.pipe == "d2h_dma":
                    d2h = max(d2h, term.amount)
        call = spec.execution.memory.memfabric_call
        if call.present:
            direction = call.value.direction.value_or("read")
            payload = call.value.payload_bytes.value_or(0.0)
            if direction == "h2d":
                h2d = max(h2d, payload)
            elif direction == "d2h":
                d2h = max(d2h, payload)
    for item in work_items:
        res = str(item.resource or "").strip().lower()
        amt = float(item.amount or 0.0)
        if amt <= 0.0:
            continue
        if res == "h2d" or res.startswith(_HOST_SOLO_H2D_PREFIX):
            h2d = max(h2d, amt)
        elif res == "d2h" or res.startswith(_HOST_SOLO_D2H_PREFIX):
            d2h = max(d2h, amt)
    return h2d, d2h


def _resolve_die_for_occ(case: Case | None, occ: OpOccurrence) -> Device | None:
    """Resolve the physical ``Device`` owning ``occ`` for HostStaging / RootComplex attribution."""
    if case is None:
        return None
    placement = case.machine.validate_placement(case.runtime.parallel)
    if not occ.rank.present:
        return placement.die_for_rank(placement.stage_ranks(occ.replica, occ.stage)[0])
    # A rank-qualified export row can carry a per-lane replica label.
    # The placed rank still identifies the die and its pipeline stage.
    coord = placement.coord_for_physical_rank(GlobalRank(occ.rank.value))
    if coord.stage != occ.stage:
        raise ModelingError(f"occurrence_rank_outside_stage:{occ.replica}:{occ.stage}:{_slot_value(occ.rank)}")
    return placement.die_for_rank(occ.rank.value)


def _resolve_hbm_direction(
    spec: OpSpec | None, total: float, work_read: float, work_write: float,
    read_obs: Sequence[TensorRangeObligation], write_obs: Sequence[TensorRangeObligation],
) -> tuple[float, float, float]:
    if read_obs or write_obs:
        per_die = _union_directional_hbm_by_die(read_obs, write_obs)
        read = float(sum(r for r, _ in per_die.values()))
        write = float(sum(w for _, w in per_die.values()))
        return read, write, read + write
    if work_read > 0 or work_write > 0:
        return work_read, work_write, work_read + work_write
    if spec is not None and (copies := spec.mte2_bytes + spec.mte3_bytes) > 0:
        read = total * spec.mte2_bytes / copies
        return read, total - read, total
    return total, 0.0, total


def _hbm_read_write_l2(
    spec: OpSpec | None,
    *,
    work_items: Sequence[WorkItem] = (),
) -> tuple[float, float, float, float, float, float, float]:
    resource_work = _slot_value(spec.execution.lowering.resource_work) if spec is not None else None
    mte2 = spec.mte2_bytes if spec is not None else 0.0
    if resource_work is not None:
        mte2 += resource_work.mte2_aic_bytes + resource_work.mte2_aiv_bytes
    mte3 = spec.mte3_bytes if spec is not None else 0.0
    fixpipe = spec.quant.fixpipe_bytes.value_or(0.0) if spec is not None else 0.0
    if resource_work is not None:
        fixpipe += resource_work.fixpipe_bytes
    hbm_total = spec.hbm_bytes if spec is not None else 0.0
    copy_total = mte2 + mte3 + fixpipe

    read_obs, write_obs = _extract_spec_directional_hbm(spec)
    dir_work_r = resource_work.hbm_read_bytes if resource_work is not None else 0.0
    dir_work_w = resource_work.hbm_write_bytes if resource_work is not None else 0.0
    observed_l2_bytes = {item.resource: item.amount for item in work_items if item.resource in {"l2_hit", "l2_miss"}}
    for item in work_items:
        res = str(item.resource or "").strip().lower()
        amt = float(item.amount or 0.0)
        if amt <= 0.0:
            continue
        if res in _HBM_READ_WORK_KEYS:
            dir_work_r += amt
        elif res in _HBM_WRITE_WORK_KEYS:
            dir_work_w += amt

    hbm_read, hbm_write, hbm_total = _resolve_hbm_direction(
        spec, hbm_total, dir_work_r, dir_work_w, read_obs, write_obs,
    )

    l2_total = sum(observed_l2_bytes.values())
    if len(observed_l2_bytes) == 2 and l2_total > 0:
        l2_hit = observed_l2_bytes["l2_hit"] / l2_total
    elif copy_total > 0.0 and hbm_total > 0.0 and hbm_total < copy_total:
        l2_hit = max(0.0, min(1.0, 1.0 - hbm_total / copy_total))
    else:
        l2_hit = 0.0
    return hbm_read, hbm_write, hbm_total, mte2, mte3, fixpipe, l2_hit * 100.0


def _step_shared_rc_bounds_ns(
    op_rows: Sequence[OperatorExportRow],
    case: Case | None,
) -> tuple[int, int]:
    """Sum step H2D/D2H bytes per shared ``RootComplexKey`` before converting to ns cuts."""
    machine = case.machine if case is not None else None
    host_rates = _resolve_host_physical_rates(machine) if machine is not None else {}
    rc_bytes: dict[str, float] = defaultdict(float)
    for row in op_rows:
        die_obj = _resolve_die_for_occ(case, row.occurrence)
        for direction, payload in (("h2d", float(row.h2d_bytes or 0.0)), ("d2h", float(row.d2h_bytes or 0.0))):
            if payload <= 0.0:
                continue
            if machine is not None and die_obj is not None:
                dem = host_transfer_demand(machine, die_obj, direction, payload)
                for name, amount in dem.items():
                    if name.startswith(_HOST_RC_PIPE_PREFIX) and amount > 0:
                        rc_bytes[name] += amount
            else:
                node_id = int(die_obj.node) if die_obj is not None else int(row.host_node_id)
                rc_id = (
                    str(die_obj.root_complex_id or row.host_root_complex_id or "rc0")
                    if die_obj is not None
                    else (row.host_root_complex_id or "rc0")
                )
                rc_key = RootComplexKey(node=node_id, root_complex_id=rc_id, direction=direction)
                rc_bytes[rc_key.resource_name()] += payload
    max_rc_h2d = 0
    max_rc_d2h = 0
    for rc_name, total_b in rc_bytes.items():
        if total_b <= 0.0:
            continue
        direction = rc_name.rsplit(":", 1)[-1]
        rate_bps = _number(host_rates.get(f"{direction}_rc_physical_ceiling_bps") or 0.0, "rc_physical_ceiling_bps")
        if rate_bps <= 0.0:
            continue
        cut_ns = inward_floor_ns(Fraction(total_b) * NS_PER_SECOND / Fraction(rate_bps))
        if direction == "h2d":
            max_rc_h2d = max(max_rc_h2d, cut_ns)
        elif direction == "d2h":
            max_rc_d2h = max(max_rc_d2h, cut_ns)
    return max_rc_h2d, max_rc_d2h


def _apply_step_directional_hbm_unions(
    op_rows: Sequence[OperatorExportRow],
    per_op_demands_ns: Sequence[Mapping[str, int]],
    local_by_die: dict[tuple[int, int, int | None], dict[str, int]],
    *,
    case: Case | None,
    peaks_by_stage: Mapping[int, _StagePeaks] | None,
) -> None:
    """Replace per-die additive HBM sums with exact directional interval-union compulsory cuts."""
    by_stage_reads: dict[tuple[int, int], list[TensorRangeObligation]] = defaultdict(list)
    by_stage_writes: dict[tuple[int, int], list[TensorRangeObligation]] = defaultdict(list)
    by_stage_deduct: dict[tuple[int, int], dict[tuple[int, int, int | None], list[int]]] = defaultdict(dict)

    for row, dem in zip(op_rows, per_op_demands_ns, strict=True):
        occ = row.occurrence
        stage_key = (int(occ.replica), int(occ.stage))
        r_obs, w_obs = _extract_spec_directional_hbm(_slot_value(row.op_spec))
        if r_obs or w_obs:
            by_stage_reads[stage_key].extend(r_obs)
            by_stage_writes[stage_key].extend(w_obs)
            occ_key = (stage_key[0], stage_key[1], _slot_value(occ.rank))
            pair = by_stage_deduct[stage_key].setdefault(occ_key, [0, 0])
            pair[0] += int(dem.get("hbm_read", 0))
            pair[1] += int(dem.get("hbm_write", 0))

    interval_stages = by_stage_reads.keys() | by_stage_writes.keys()
    for stage_key in interval_stages:
        replica, stage = stage_key
        peaks = (peaks_by_stage or {}).get(stage)
        if peaks is None and case is not None:
            peaks = _die_peaks_for_stage(case, stage, replica)
        if peaks is None:
            continue
        for occ_key, (ded_r, ded_w) in by_stage_deduct.get(stage_key, {}).items():
            bucket = local_by_die.get(occ_key)
            if bucket is not None:
                bucket["hbm_read"] = max(0, bucket["hbm_read"] - ded_r)
                bucket["hbm_write"] = max(0, bucket["hbm_write"] - ded_w)
        per_die = _union_directional_hbm_by_die(
            by_stage_reads[stage_key],
            by_stage_writes[stage_key],
            compose_visibility=True,
        )
        hbm_r_bps = float(peaks["hbm_read_bytes_per_s"] or 0.0)
        hbm_w_bps = float(peaks["hbm_write_bytes_per_s"] or 0.0)
        alpha = float(peaks.get("hbm_rw_alpha", 0.0) or 0.0)
        for die_id, (union_r, union_w) in per_die.items():
            hbm_r_ns, hbm_w_ns = _coupled_hbm_demands_ns(
                float(union_r), float(union_w), hbm_r_bps, hbm_w_bps, alpha,
            )
            target_key = (replica, stage, int(die_id))
            target_bucket = local_by_die.get(target_key)
            if target_bucket is None:
                target_bucket = {name: 0 for name in CERT_RESOURCE_NAMES}
                local_by_die[target_key] = target_bucket
            target_bucket["hbm_read"] += hbm_r_ns
            target_bucket["hbm_write"] += hbm_w_ns
        if len(per_die) == 1:
            rankless = local_by_die.get((replica, stage, None))
            if rankless is not None and (rankless["hbm_read"] > 0 or rankless["hbm_write"] > 0):
                only_die = next(iter(per_die))
                target_bucket = local_by_die[(replica, stage, int(only_die))]
                target_bucket["hbm_read"] += rankless["hbm_read"]
                target_bucket["hbm_write"] += rankless["hbm_write"]
                rankless["hbm_read"] = 0
                rankless["hbm_write"] = 0


def _project_replay_step_bounds(
    op_rows: Sequence[OperatorExportRow],
    per_op_demands_ns: Sequence[Mapping[str, int]],
    *,
    step_eval: StepEvaluation | None,
    step_span_ns: int | None = None,
    evaluated_l_star_ns: int | None = None,
    evaluated_cert_valid: bool | None = None,
    case: Case | None = None,
    peaks_by_stage: Mapping[int, _StagePeaks] | None = None,
) -> tuple[int, bool, tuple[str, ...]]:
    """Project legacy replay bounds per die, root complex, and directed link."""
    if not op_rows or not per_op_demands_ns:
        return 0, True, ()
    if len(op_rows) != len(per_op_demands_ns):
        raise ModelingError(
            f"project_row_demand_length_mismatch:{len(op_rows)}!={len(per_op_demands_ns)}"
        )
    if any(int(row.repeat_count) != 1 for row in op_rows):
        raise ModelingError(
            "cannot_project_folded_display_graph: step bounds must project from unfolded rows"
        )
    eff_case = case if case is not None else (_slot_value(step_eval.effective_case) if step_eval is not None else None)
    local_by_die: dict[tuple[int, int, int | None], dict[str, int]] = {}
    op_min_by_occ: dict[OpOccurrence, int] = {}
    preds_by_occ: dict[OpOccurrence, tuple[OpOccurrence, ...]] = {}
    for row, dem in zip(op_rows, per_op_demands_ns, strict=True):
        occ = row.occurrence
        die_key = (int(occ.replica), int(occ.stage), _slot_value(occ.rank))
        bucket = local_by_die.get(die_key)
        if bucket is None:
            bucket = {name: 0 for name in CERT_RESOURCE_NAMES}
            local_by_die[die_key] = bucket
        for name in CERT_RESOURCE_NAMES:
            bucket[name] += int(dem.get(name, 0))
        op_min_by_occ[occ] = max(0, max((int(v) for v in dem.values()), default=0))
        preds_by_occ[occ] = row.predecessors

    _apply_step_directional_hbm_unions(
        op_rows, per_op_demands_ns, local_by_die, case=eff_case, peaks_by_stage=peaks_by_stage,
    )

    res_max_by_name: dict[str, int] = {
        name: max((bucket.get(name, 0) for bucket in local_by_die.values()), default=0)
        for name in CERT_LOCAL_RESOURCE_NAMES
    }
    rc_h2d_ns, rc_d2h_ns = _step_shared_rc_bounds_ns(op_rows, eff_case)
    res_max_by_name[CERT_HOST_RC_H2D_NAME] = rc_h2d_ns
    res_max_by_name[CERT_HOST_RC_D2H_NAME] = rc_d2h_ns
    if step_eval is not None and (step_eval.transport_obligations or step_eval.operators):
        tb_summary = step_transport_bound_ms(step_eval)
        transport_ns = inward_floor_ns(Fraction(max(0.0, tb_summary["bound_ms"])) * NS_PER_MS)
    else:
        transport_ns = max(
            (bucket.get(CERT_FABRIC_RESOURCE_NAME, 0) for bucket in local_by_die.values()),
            default=0,
        )
    res_max_by_name[CERT_FABRIC_RESOURCE_NAME] = transport_ns

    cp_cache: dict[OpOccurrence, int] = {}
    visiting: set[OpOccurrence] = set()
    for occ in op_min_by_occ:
        if occ in cp_cache:
            continue
        stack: list[tuple[OpOccurrence, bool]] = [(occ, False)]
        while stack:
            node, expanded = stack.pop()
            if node in cp_cache:
                continue
            if expanded:
                visiting.discard(node)
                best_pred = max((cp_cache[p] for p in preds_by_occ.get(node, ()) if p in cp_cache), default=0)
                cp_cache[node] = op_min_by_occ[node] + best_pred
                continue
            if node in visiting:
                cp_cache[node] = op_min_by_occ[node]
                continue
            visiting.add(node)
            stack.append((node, True))
            for pred in preds_by_occ.get(node, ()):
                if pred in op_min_by_occ and pred not in cp_cache:
                    stack.append((pred, False))

    dag_cp_ns = max(cp_cache.values(), default=0)
    projected_l_star_ns = max(max(res_max_by_name.values(), default=0), dag_cp_ns)
    use_evaluated = evaluated_l_star_ns is not None and int(evaluated_l_star_ns) > 0
    l_star_ns = int(evaluated_l_star_ns) if use_evaluated and evaluated_l_star_ns is not None else projected_l_star_ns

    tight: list[str] = []
    ref_ns = projected_l_star_ns if use_evaluated else l_star_ns
    if ref_ns > 0:
        for name, total in res_max_by_name.items():
            if total == ref_ns:
                tight.append(name)
        if dag_cp_ns == ref_ns:
            tight.append("critical_path")
    if use_evaluated and evaluated_cert_valid is not None:
        cert_valid = bool(evaluated_cert_valid)
    elif step_span_ns is not None:
        cert_valid = l_star_ns <= int(step_span_ns)
    else:
        min_s = min(int(round(r.start_us * NS_PER_US)) for r in op_rows)
        max_e = max(int(round(r.end_us * NS_PER_US)) for r in op_rows)
        cert_valid = l_star_ns <= max(0, max_e - min_s)
    return int(l_star_ns), bool(cert_valid), tuple(tight)


def _assign_op_archetype(
    op_id: str,
    spec: OpSpec | None,
    archetypes_by_id: Mapping[str, LayerArchetypeSpec],
    target_arch_by_rep_layer: Mapping[int, LayerArchetypeSpec],
    *,
    occurrence: OpOccurrence | None = None,
    tail_closure: frozenset[OpOccurrence] = frozenset(),
    absorbed_source_ops: Sequence[str] = (),
) -> LayerArchetypeSpec:
    if occurrence is not None and occurrence in tail_closure:
        return archetypes_by_id["target_tail"]
    oid = str(op_id)
    layer_idx = extract_layer_index(oid, spec.layer if spec is not None else None)
    if layer_idx is None and absorbed_source_ops:
        for src in absorbed_source_ops:
            src_str = str(src or "")
            if src_str.startswith("draft"):
                oid = src_str
                layer_idx = extract_layer_index(src_str, None)
                break
            src_layer = extract_layer_index(src_str, None)
            if src_layer is not None:
                layer_idx = src_layer
                break
    if oid.startswith("draft"):
        if ".context_kv" in oid:
            return archetypes_by_id.get("draft_context_kv") or next(iter(archetypes_by_id.values()))
        if ".s" in oid and layer_idx is not None:
            return archetypes_by_id.get("draft_arch_0") or next(iter(archetypes_by_id.values()))
        if any(tok in oid for tok in ("final_norm", "logits", "markov", "select_hidden", ".final.")):
            return archetypes_by_id.get("draft_tail") or next(iter(archetypes_by_id.values()))
        return archetypes_by_id.get("draft_pre") or next(iter(archetypes_by_id.values()))
    if oid.startswith("final.") or oid in {"sp_output_gather", "final_norm", "logits", "logits_gather", "accept"}:
        return archetypes_by_id["target_tail"]
    if layer_idx is not None and layer_idx in target_arch_by_rep_layer:
        return target_arch_by_rep_layer[layer_idx]
    if oid in {"embedding", "sp_shard", "iteration_input"} or (layer_idx is None and "final" not in oid):
        return archetypes_by_id["target_embed"]
    return archetypes_by_id["target_tail"]


def _harmonic_cube_peak_rate(
    pairs: Sequence[tuple[float, float]], fallback: float,
) -> float:
    """Compute FLOP-weighted harmonic Cube peak rate across mixed-precision members."""
    tot_flops = 0.0
    busy_s = 0.0
    for fl, pk in pairs:
        if fl > 0.0 and pk > 0.0:
            tot_flops += fl
            busy_s += fl / pk
    return (tot_flops / busy_s) if (tot_flops > 0.0 and busy_s > 0.0) else fallback


def _reachable_external_succs(
    start: OpOccurrence,
    member_set: set[OpOccurrence],
    succs_by_occ: Mapping[OpOccurrence, set[OpOccurrence]],
) -> set[OpOccurrence]:
    """Return all external successors reachable from ``start`` through ``member_set``."""
    ext: set[OpOccurrence] = set()
    visited: set[OpOccurrence] = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for succ in succs_by_occ.get(cur, ()):
            if succ in member_set:
                if succ not in visited:
                    visited.add(succ)
                    stack.append(succ)
            else:
                ext.add(succ)
    return ext


def _redirect_collapsed_back_edges(
    back_preds: Mapping[OpOccurrence, Sequence[OpOccurrence]],
    members: set[OpOccurrence], preds: dict[OpOccurrence, list[OpOccurrence]],
    succs: dict[OpOccurrence, set[OpOccurrence]],
) -> None:
    for member, predecessors in back_preds.items():
        for successor in _reachable_external_succs(member, members, succs):
            preds[successor].extend(predecessors)
            for predecessor in predecessors:
                if predecessor in preds and predecessor != successor:
                    succs[predecessor].add(successor)


def _contract_collapsed_dag_preds(
    rows: Sequence[OperatorExportRow],
    out_rows: list[OperatorExportRow],
    group_members: Mapping[_CollapsedGroup, Sequence[OpOccurrence]],
    group_collapsed_occ: Mapping[_CollapsedGroup, OpOccurrence],
    renamed_occ: Mapping[OpOccurrence, OpOccurrence],
) -> list[OperatorExportRow]:
    """Rewrite collapsed-node predecessors by ``OpOccurrence`` without cycles or lost causality."""
    preds_by_occ: dict[OpOccurrence, list[OpOccurrence]] = {r.occurrence: list(r.predecessors) for r in rows}
    succs_by_occ: dict[OpOccurrence, set[OpOccurrence]] = defaultdict(set)
    for r in rows:
        for p in r.predecessors:
            if p in preds_by_occ and p != r.occurrence:
                succs_by_occ[p].add(r.occurrence)

    for key, members in group_members.items():
        collapsed_occ = group_collapsed_occ[key]
        member_set = set(members)
        desc: set[OpOccurrence] = set()
        stack = [s for m in members for s in succs_by_occ.get(m, ()) if s not in member_set]
        while stack:
            cur = stack.pop()
            if cur in desc:
                continue
            desc.add(cur)
            for nxt in succs_by_occ.get(cur, ()):
                if nxt not in desc and nxt not in member_set:
                    stack.append(nxt)

        safe_preds: list[OpOccurrence] = []
        back_preds_by_member: dict[OpOccurrence, list[OpOccurrence]] = {}
        for m in members:
            back_list: list[OpOccurrence] = []
            for p in preds_by_occ.get(m, []):
                if p in member_set:
                    continue
                if p in desc:
                    back_list.append(p)
                else:
                    safe_preds.append(p)
            if back_list:
                back_preds_by_member[m] = back_list

        ext_succs: set[OpOccurrence] = set()
        for m in members:
            for succ in succs_by_occ.get(m, ()):
                if succ not in member_set:
                    ext_succs.add(succ)
        _redirect_collapsed_back_edges(back_preds_by_member, member_set, preds_by_occ, succs_by_occ)

        new_preds = list({p: None for p in safe_preds if p not in member_set and p != collapsed_occ})
        for m in members:
            for p in preds_by_occ.get(m, []):
                succs_by_occ.get(p, set()).discard(m)
            preds_by_occ.pop(m, [])
            succs_by_occ.pop(m, set())
        preds_by_occ[collapsed_occ] = new_preds
        succs_by_occ[collapsed_occ] = ext_succs
        for p in new_preds:
            if p in preds_by_occ and p != collapsed_occ:
                succs_by_occ[p].add(collapsed_occ)
        for succ in ext_succs:
            preds_by_occ[succ] = list({
                (collapsed_occ if p in member_set else p): None
                for p in preds_by_occ.get(succ, [])
            })

    rebuilt: list[OperatorExportRow] = []
    for row in out_rows:
        raw_preds = preds_by_occ.get(row.occurrence, list(row.predecessors))
        clean_preds = tuple({
            predecessor: None
            for p in raw_preds
            if (predecessor := renamed_occ.get(p, p)) != row.occurrence
        })
        rebuilt.append(replace(row, predecessors=clean_preds) if clean_preds != row.predecessors else row)
    return rebuilt


def _collapse_micro_split_ops(
    rows: list[OperatorExportRow],
    demands: list[dict[str, int]],
) -> tuple[list[OperatorExportRow], list[dict[str, int]]]:
    """[Cohesive-Pipeline] Preserve exact work and dependencies when collapsing micro-split display rows."""
    out_rows: list[OperatorExportRow] = []
    out_demands: list[dict[str, int]] = []
    group_pos: dict[_CollapsedGroup, int] = {}
    group_counts: dict[_CollapsedGroup, int] = {}
    group_is_recover: dict[_CollapsedGroup, bool] = {}
    group_members: dict[_CollapsedGroup, list[OpOccurrence]] = {}
    group_collapsed_occ: dict[_CollapsedGroup, OpOccurrence] = {}
    renamed_occ: dict[OpOccurrence, OpOccurrence] = {}
    for row, dem in zip(rows, demands, strict=True):
        match = _RECURRENT_MICRO_PATTERN.match(row.op_id)
        is_recover_ssm = False
        if match is None and row.archetype_id == "target_tail":
            match = _RECOVER_SSM_MICRO_PATTERN.match(row.op_id)
            is_recover_ssm = match is not None
        if match is None:
            out_rows.append(row)
            out_demands.append(dem)
            continue
        collapsed_id = (
            f"{match.group(1)}.{match.group(2)}"
            if match.group(1) else str(match.group(2))
        )
        occ = row.occurrence
        collapsed_occ = replace(occ, op_id=collapsed_id)
        key = (row.archetype_id, int(occ.replica), int(occ.stage), _slot_value(occ.rank), collapsed_id)
        renamed_occ[occ] = collapsed_occ
        prev_idx = group_pos.get(key)
        row_rep = max(1, int(row.repeat_count))
        if prev_idx is None:
            first_scale = float(row_rep) if is_recover_ssm else 1.0
            group_pos[key] = len(out_rows)
            group_counts[key] = row_rep
            group_is_recover[key] = is_recover_ssm
            group_members[key] = [occ]
            group_collapsed_occ[key] = collapsed_occ
            first_dur_ns = op_dur_int_ns(row, row_rep)
            first_exp_ns = op_exposed_int_ns(row, row_rep)
            dem_max = max((int(v) for v in dem.values()), default=0)
            first_ls_ns = dem_max if dem_max > 0 else op_lstar_int_ns(row, row_rep)
            out_rows.append(replace(
                row,
                occurrence=collapsed_occ,
                op_id=collapsed_id,
                layer=EMPTY_SLOT if is_recover_ssm else row.layer,
                dur_ns=first_dur_ns,
                exposed_ns=first_exp_ns,
                l_star_ns=first_ls_ns,
                flops=row.flops * first_scale,
                vector_ops=row.vector_ops * first_scale,
                hbm_read_bytes=row.hbm_read_bytes * first_scale,
                hbm_write_bytes=row.hbm_write_bytes * first_scale,
                hbm_total_bytes=row.hbm_total_bytes * first_scale,
                mte2_bytes=row.mte2_bytes * first_scale,
                mte3_bytes=row.mte3_bytes * first_scale,
                fixpipe_bytes=row.fixpipe_bytes * first_scale,
                link_bytes=row.link_bytes * first_scale,
            ))
            out_demands.append(dem)
            continue
        group_counts[key] += row_rep
        group_members[key].append(occ)
        base = out_rows[prev_idx]
        b_dem = out_demands[prev_idx]
        base_rep = max(1, int(base.repeat_count))
        work_scale = float(row_rep) if is_recover_ssm else (float(row_rep) / float(base_rep))
        merged_dem = {name: int(b_dem.get(name, 0)) + int(dem.get(name, 0)) for name in CERT_RESOURCE_NAMES}
        new_dur_ns = int(base.dur_ns) + op_dur_int_ns(row, row_rep)
        new_exposed_ns = int(base.exposed_ns) + op_exposed_int_ns(row, row_rep)
        new_l_star_ns = max((int(v) for v in merged_dem.values()), default=0)
        denom_us = float(base_rep) * NS_PER_US
        new_dur = float(new_dur_ns) / denom_us if new_dur_ns > 0 else (base.dur_us + row.dur_us * work_scale)
        new_exposed = float(new_exposed_ns) / denom_us if new_exposed_ns > 0 else (base.exposed_dur_us + row.exposed_dur_us * work_scale)
        new_l_star = float(new_l_star_ns) / denom_us
        merged_cube_peak = _harmonic_cube_peak_rate(
            ((base.flops, base.cube_peak_flops_per_s), (row.flops * work_scale, row.cube_peak_flops_per_s)),
            base.cube_peak_flops_per_s,
        )
        out_rows[prev_idx] = replace(
            base,
            start_us=min(base.start_us, row.start_us), end_us=max(base.end_us, row.end_us),
            dur_us=new_dur, exposed_dur_us=new_exposed,
            dur_ns=new_dur_ns, exposed_ns=new_exposed_ns, l_star_ns=new_l_star_ns,
            host_bubble_ns=base.host_bubble_ns + row.host_bubble_ns,
            is_overlapped=(new_exposed_ns == 0 and new_dur_ns > 0),
            flops=base.flops + row.flops * work_scale,
            cube_peak_flops_per_s=merged_cube_peak,
            vector_ops=base.vector_ops + row.vector_ops * work_scale,
            hbm_read_bytes=base.hbm_read_bytes + row.hbm_read_bytes * work_scale,
            hbm_write_bytes=base.hbm_write_bytes + row.hbm_write_bytes * work_scale,
            hbm_total_bytes=base.hbm_total_bytes + row.hbm_total_bytes * work_scale,
            mte2_bytes=base.mte2_bytes + row.mte2_bytes * work_scale,
            mte3_bytes=base.mte3_bytes + row.mte3_bytes * work_scale,
            fixpipe_bytes=base.fixpipe_bytes + row.fixpipe_bytes * work_scale,
            link_bytes=base.link_bytes + row.link_bytes * work_scale,
            l_star_lean_us=new_l_star, gap_us=new_dur - new_l_star,
            gap_ratio=(Metric.unobserved() if (raw_gap_ratio := new_dur / new_l_star) is None else Metric.present(raw_gap_ratio)) if new_l_star > 0.0 else (Metric.unobserved()),
        )
        out_demands[prev_idx] = merged_dem
    if renamed_occ:
        for key, pos in group_pos.items():
            cnt = max(1, int(group_counts.get(key, 1)))
            row_cur = out_rows[pos]
            if group_is_recover.get(key, False):
                inv = 1.0 / float(cnt)
                per_call_dem = {name: int(out_demands[pos].get(name, 0)) // cnt for name in CERT_RESOURCE_NAMES}
                per_call_dur = float(row_cur.dur_ns) / (float(cnt) * NS_PER_US) if row_cur.dur_ns > 0 else row_cur.dur_us * inv
                per_call_exp = float(row_cur.exposed_ns) / (float(cnt) * NS_PER_US) if row_cur.exposed_ns > 0 else row_cur.exposed_dur_us * inv
                per_call_lstar = float(row_cur.l_star_ns) / (float(cnt) * NS_PER_US) if row_cur.l_star_ns > 0 else float(max((int(v) for v in per_call_dem.values()), default=0)) / NS_PER_US
                fully_hidden = int(row_cur.exposed_ns) == 0 and int(row_cur.dur_ns) > 0
                eff = (
                    min(1.0, per_call_lstar / per_call_dur)
                    if (per_call_dur > 0.0 and per_call_lstar > 0.0) else None
                )
                clean_role = _RECOVER_SSM_ROLE_CLEAN_RE.sub("", row_cur.logical_role or "").strip()
                out_demands[pos] = per_call_dem
                out_rows[pos] = replace(
                    row_cur,
                    repeat_count=cnt,
                    end_us=row_cur.start_us + per_call_dur,
                    dur_us=per_call_dur,
                    exposed_dur_us=0.0 if fully_hidden else per_call_exp,
                    is_overlapped=fully_hidden,
                    flops=row_cur.flops * inv,
                    vector_ops=row_cur.vector_ops * inv,
                    hbm_read_bytes=row_cur.hbm_read_bytes * inv,
                    hbm_write_bytes=row_cur.hbm_write_bytes * inv,
                    hbm_total_bytes=row_cur.hbm_total_bytes * inv,
                    mte2_bytes=row_cur.mte2_bytes * inv,
                    mte3_bytes=row_cur.mte3_bytes * inv,
                    fixpipe_bytes=row_cur.fixpipe_bytes * inv,
                    link_bytes=row_cur.link_bytes * inv,
                    l_star_lean_us=per_call_lstar,
                    gap_us=0.0 if fully_hidden else max(0.0, per_call_dur - per_call_lstar),
                    gap_ratio=(Metric.unobserved()) if fully_hidden else ((Metric.unobserved() if (raw_gap_ratio := per_call_dur / per_call_lstar) is None else Metric.present(raw_gap_ratio)) if per_call_lstar > 0.0 else (Metric.unobserved())),
                    roofline_efficiency=Metric.unobserved() if eff is None else Metric.present(eff),
                    ascend_kernel=_RECOVER_SSM_KERNEL_NAME,
                    logical_role=clean_role or row_cur.logical_role,
                )
        out_rows = _contract_collapsed_dag_preds(rows, out_rows, group_members, group_collapsed_occ, renamed_occ)
    return out_rows, out_demands


def _resolved_execution_dtype(spec: OpSpec | None) -> str:
    """Read resolved execution Cube/compute precision from a prepared ``OpSpec``."""
    if spec is None:
        return ""
    exec_dt = spec.quant.execution_compute_format.text_or("").strip()
    if exec_dt:
        return exec_dt
    return str(spec.dtype or "").strip()


class _OperatorLabel(TypedDict):
    op_id: str
    family: str
    recipe: str


class _RawRecord(_OperatorLabel):
    ordinal: int
    topology: OccurrenceTopology
    occurrence: OpOccurrence
    spec: OpSpec | None
    kernel_binding: KernelBinding | None
    precision_abi: TensorPrecisionABI | None
    stream: StreamId
    shape: tuple[int, ...]
    dtype: str
    predecessors: tuple[OpOccurrence, ...]
    work: tuple[WorkItem, ...]
    implementation: str
    transport_obligations: _Transport | None
    reshard_action: ReshardAction | None
    transport_bound_ms: float | None
    origin_row: OriginStepRow | None
    start_us: float
    end_us: float


def _sealed_origin_timeline(step: OriginStepEvaluation) -> tuple[OriginStepRow, ...]:
    receipt = step.evaluated_origin
    plan = step.physical_plan
    if receipt.physical_plan_sha256 != plan.physical_plan_sha256:
        raise ModelingError("origin_evaluation_plan_mismatch")
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    physical = {kernel.occurrence_key: kernel for _, kernels in plan.kernels_by_rank for kernel in kernels}
    timeline: list[OriginStepRow] = []
    for row in step.operators:
        occurrence = row.occurrence
        if not isinstance(row, OriginStepRow) or not occurrence.rank.present:
            raise ModelingError(f"origin_kernel_receipt_required:{occurrence}")
        key = occurrence.replica, occurrence.stage, occurrence.rank.value, occurrence.op_id
        kernel, planned = evaluated.get(key), physical.get(key)
        if kernel is None or planned is None:
            raise ModelingError(f"origin_kernel_receipt_required:{occurrence}")
        if row.evaluated_kernel is not kernel or row.physical_kernel is not planned:
            row = replace(row, evaluated_kernel=kernel, physical_kernel=planned)
        timeline.append(row)
    return tuple(timeline)


@overload
def origin_exposed_clocks(step: OriginStepEvaluation) -> AdditiveClocks: ...


@overload
def origin_exposed_clocks(
    step: OriginStepEvaluation, *, previous: OriginStepEvaluation, host_arrival_ns: int,
) -> CrossStepClocks: ...


def origin_exposed_clocks(
    step: OriginStepEvaluation, *, previous: OriginStepEvaluation | None = None, host_arrival_ns: int | None = None,
) -> AdditiveClocks | CrossStepClocks:
    """Attribute one origin or replay its dependency on the preceding DSpark snapshot."""
    if previous is not None and host_arrival_ns is not None:
        return _replay_dspark_cross_step(previous, step, host_arrival_ns=host_arrival_ns)
    if previous is not None or host_arrival_ns is not None:
        raise ModelingError("dspark_cross_step_replay_inputs_incomplete")
    origin = step.evaluated_origin
    if origin.physical_plan_sha256 != step.physical_plan.physical_plan_sha256:
        raise ModelingError("origin_evaluation_plan_mismatch")
    summary = origin.summary
    start = summary.obs_wall.value.s_ns if summary.obs_wall.present else 0
    end = summary.step_span_ns
    intervals: list[ClockInterval] = []
    for kernel in origin.kernels:
        intervals.append(ClockInterval(
            kernel_clock_occurrence(*kernel.occurrence_key), _clock_lane(kernel.occurrence_key[2], kernel.stream_id),
            kernel.bound_type, kernel.start_ns, kernel.end_ns,
        ))
    if origin.non_kernel_ledger.present:
        intervals.extend(
            ClockInterval(
                f"non-kernel:{index}:{record.op_or_event_name}",
                "" if record.record_kind == "event_wait" else f"device-record:{record.device_id}:{record.stream_id}",
                record.record_kind, record.start_ns, record.start_ns + record.duration_ns,
            )
            for index, record in enumerate(origin.non_kernel_ledger.value.records)
            if record.join_status == "matched"
        )
    return ExposedClocks.attribute(intervals, start_ns=start, terminal_ns=end)


def _clock_lane(die: int, stream: int) -> str:
    return f"device:{die}:{stream}"


def _replay_dspark_cross_step(
    previous: OriginStepEvaluation, following: OriginStepEvaluation, *, host_arrival_ns: int,
) -> CrossStepClocks:
    """Replay two DSpark invocations on one Engine with the runner's snapshot wait."""
    from mindie_agent.sim.hub.evaluator import (
        event_time,
        replay_primitive_table,
        submit_iteration_plan,
    )
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.prediction.runtime.engine_types import Event
    from mindie_agent.sim.prediction.runtime.host_submission import (
        clock_ns,
        submit_runner_state_snapshot,
    )

    if (type(host_arrival_ns) is not int or host_arrival_ns < 0
            or not previous.effective_case.present or not following.effective_case.present):
        raise ModelingError("dspark_cross_step_replay_required")
    previous_case, next_case = previous.effective_case.value, following.effective_case.value
    if (any(_origin_speculative_method(case) != "dspark" for case in (previous_case, next_case))
            or previous.deployment_role != following.deployment_role or previous.stack_id != following.stack_id
            or previous_case.machine != next_case.machine or previous_case.runtime != next_case.runtime):
        raise ModelingError("dspark_cross_step_runner_mismatch")
    if following.request.state_version != previous.request.state_version + 1:
        raise ModelingError("dspark_cross_step_snapshot_generation_mismatch")
    prior_plan, plan = previous.physical_plan, following.physical_plan
    if not prior_plan.execution_envelope.present:
        raise ModelingError("dspark_cross_step_runner_schedule_missing")
    schedule = prior_plan.execution_envelope.value.runner_schedule
    state_replicas = {replica: transfer.state_bytes for replica, transfer in schedule.transfers_by_replica
                      if transfer.state_bytes}
    if not schedule.runner_io or not state_replicas:
        raise ModelingError("dspark_cross_step_snapshot_branch_inactive")
    prior_table, next_table = replay_primitive_table(prior_plan), replay_primitive_table(plan)
    prior_spine = CanonicalOriginSpine(previous_case, primitive_table=prior_table)
    next_spine = CanonicalOriginSpine(next_case, primitive_table=next_table)
    first = submit_iteration_plan(
        prior_plan, tuple(kernel for _, kernels in prior_plan.kernels_by_rank for kernel in kernels),
        prior_spine.lower_kernel, primitive_table=prior_table, namespace="prior:",
    )
    snapshot_producers = {
        f"prior:r{key[0]}:{key[1]}:d2h:computed_tokens": (key, kernel.occurrence_key)
        for key, kernel in first.occurrences.items()
        if key[0] in state_replicas and kernel.family == "token_commit"
    }
    engine = first.engine
    snapshots = [event for event in first.result_ready if event.name in snapshot_producers]
    covered = {snapshot_producers[event.name][0][0] for event in snapshots}
    dma_band = prior_plan.hardware_env.primitive_band("P20_host_dma_sync", "pinned_dma_startup_ns")
    for replica in sorted(state_replicas.keys() - covered):
        publishers = tuple((key, kernel) for key, kernel in first.occurrences.items()
                           if key[0] == replica and key in prior_plan.execution_envelope.value.logical_roots
                           and isinstance(kernel.spec, VectorNormKernelSpec)
                           and kernel.spec.variant == "rejection_sampler" and kernel.family == "acceptance")
        if len(publishers) != 1:
            raise ModelingError(f"dspark_cross_step_snapshot_event_missing:{replica}")
        (key, publisher), = publishers
        rank = publisher.occurrence_key[2]
        die = next(die for die in previous_case.machine.dies if die.rank == rank)
        name = f"prior:r{replica}:{key[1]}:d2h:computed_tokens"
        snapshots.append(submit_runner_state_snapshot(
            engine, previous_case.machine, die, name, state_bytes=state_replicas[replica],
            dma_startup_ms=dma_band.value / NS_PER_MS if dma_band.found else 0.0, after=first.completion[key],
        ))
        snapshot_producers[name] = key, publisher.occurrence_key
    arrived = engine.submit("next:host_arrival", release=host_arrival_ns / NS_PER_MS)
    released = engine.submit("next:computed_tokens_wait", after=(arrived, *snapshots))
    next_step = submit_iteration_plan(
        plan, tuple(kernel for _, kernels in plan.kernels_by_rank for kernel in kernels),
        next_spine.lower_kernel, primitive_table=next_table,
        engine=Slot.of(engine), die_map=Slot.of({rank: rank for rank, _ in plan.kernels_by_rank}),
        predecessor_events=(released,), namespace="next:",
    )
    engine.advance()
    def snapshot_order(event: Event) -> tuple[float, str]:
        return event_time(event), event.name

    snapshot = max(snapshots, key=snapshot_order)
    key, producer = snapshot_producers[snapshot.name]
    host_submit = min(clock_ns(event_time(host)) for _, host, _, _ in next_step.dispatch.values())
    device_issue = min(clock_ns(event_time(issue)) for _, _, _, issue in next_step.dispatch.values())
    wait = CrossStepWait(
        kernel_clock_occurrence(*producer), previous.request.state_version, clock_ns(event_time(first.completion[key])),
        clock_ns(event_time(snapshot)), host_arrival_ns, host_submit, device_issue,
    )
    if clock_ns(event_time(released)) != wait.release_ns:
        raise ModelingError("dspark_cross_step_wait_release_mismatch")
    categories = {kernel.occurrence_key: kernel.bound_type for kernel in following.evaluated_origin.kernels}
    intervals = [wait.interval()]
    for key, (ready, done, _) in next_step.events.items():
        kernel = next_step.occurrences[key]
        intervals.append(ClockInterval(
            kernel_clock_occurrence(*kernel.occurrence_key), _clock_lane(kernel.occurrence_key[2], kernel.stream_id),
            categories[kernel.occurrence_key], clock_ns(event_time(ready)), clock_ns(event_time(done)),
        ))
    terminal = max(clock_ns(event_time(event)) for event in (*next_step.completion.values(), *next_step.result_ready))
    for index, dispatch in enumerate(next_step.dispatch_intervals):
        begin, end = dispatch.bounds_ns(wait.release_ns)
        begin, end = max(begin, wait.release_ns), min(end, terminal)
        if begin < end:
            intervals.append(ClockInterval(f"dispatch:{index}", "", dispatch.kind, begin, end))
    return CrossStepClocks(wait, ExposedClocks.attribute(intervals, start_ns=host_arrival_ns, terminal_ns=terminal))


def _origin_replay_clocks(step: OriginStepEvaluation) -> OriginReplayClocks:
    physical = step.physical_plan
    origin = step.evaluated_origin
    cache_dtypes = tuple(sorted({kernel.spec.kv_dtype for _, kernels in physical.kernels_by_rank
                                 for kernel in kernels if isinstance(kernel.spec, AttentionKernelSpec)}))
    allocation = tuple(
        (die.rank, plane)
        for die in origin.memory.ledger.value.dies
        for plane in die.state_planes.planes if plane.plane in {"gqa_kv", "mla_latent", "index_k"}
    ) if origin.memory.ledger.present else ()
    return OriginReplayClocks(
        origin.receipt_sha256, physical.physical_plan_sha256, step.scenario_sha256,
        origin_exposed_clocks(step), cache_dtypes, origin.memory.kv_cache_bytes,
        canonical_sha256((physical.memory_bindings_sha256, allocation)),
        tuple(sorted({plane.page_block_tokens for _, plane in allocation})),
        tuple(sorted({plane.dtype for _, plane in allocation if plane.plane == "index_k"})),
    )


def _timeline_to_raw_records(
    timeline: Sequence[OperatorSequenceRow], *, case: Case,
    op_spec_by_occ: Mapping[OpOccurrence, OpSpec],
    step_transport_obligations: _Transport | None = None,
) -> list[_RawRecord]:
    step_obs = step_transport_obligations if isinstance(step_transport_obligations, Mapping) else {}
    records: list[_RawRecord] = []
    for row in timeline:
        occ = row.occurrence
        spec = _slot_value(row.op_spec) or op_spec_by_occ.get(occ)
        kb = _slot_value(row.kernel_binding)
        prec_abi = _slot_value(row.precision_abi)
        if prec_abi is None and spec is not None:
            prec_abi = _slot_value(spec.precision_abi)
        recipe = str(row.recipe or (spec.recipe if spec is not None else ""))
        row_obs = _slot_value(row.transport_obligations)
        if row_obs is None and step_obs:
            row_obs = _lookup_transport(step_obs, occ)
        start_ms = row.start_ms.value if row.start_ms.status == "present" else 0.0
        end_ms = row.end_ms.value if row.end_ms.status == "present" else start_ms
        start_us = max(0.0, start_ms * US_PER_MS)
        end_us = max(0.0, (end_ms or start_ms) * US_PER_MS)
        records.append({
            "ordinal": row.ordinal,
            "topology": _occurrence_topology(row, EMPTY_SLOT if spec is None else Slot.of(spec), start_us, end_us),
            "occurrence": occ,
            "op_id": occ.op_id,
            "spec": spec,
            "kernel_binding": kb,
            "precision_abi": prec_abi,
            "family": row.family,
            "recipe": recipe,
            "stream": row.stream,
            "shape": row.shape,
            "dtype": _resolved_execution_dtype(spec) or row.dtype or case.model.compute_dtype or "",
            "predecessors": row.predecessors,
            "work": tuple(row.work or ()),
            "implementation": str(row.implementation or ""),
            "transport_obligations": row_obs,
            "reshard_action": _slot_value(row.reshard_action),
            "transport_bound_ms": row.transport_bound_ms.value if row.transport_bound_ms.status == "present" else None,
            "origin_row": row if isinstance(row, OriginStepRow) else None,
            "start_us": start_us,
            "end_us": end_us,
        })
    return records


def _occurrence_topology(
    row: OperatorSequenceRow, spec: Slot[OpSpec], start_us: float, end_us: float,
) -> OccurrenceTopology:
    occurrence = row.occurrence
    op_id = occurrence.op_id
    family = row.family.strip().lower()
    capture = spec.value.capture if spec.present else EMPTY_SLOT
    draft = op_id.startswith("draft") or (capture.present and capture.value.producer_scope == "draft")
    commit = family == "recover_ssm_commit"
    return OccurrenceTopology(
        occurrence, op_id, family, row.predecessors,
        tuple(str(dep) for dep in spec.value.deps) if spec.present else (),
        start_us, end_us, draft, commit,
    )


def _attribute_full_bundle_stream0(
    rows: Sequence[OperatorExportRow],
    archetypes: Sequence[LayerArchetypeSpec],
) -> tuple[list[OperatorExportRow], tuple[LayerArchetypeSpec, ...], int, int]:
    """Run conserved integer-ns ``ExposedObserver`` attribution over full-depth native rows."""
    if not rows:
        return [], tuple(archetypes), 0, 0
    occ_to_id = {r.occurrence: str(i) for i, r in enumerate(rows)}
    intervals: list[ObservedInterval] = []
    preds: dict[str, tuple[str, ...]] = {}
    min_ns: int | None = None
    max_ns = 0
    for idx, row in enumerate(rows):
        s_ns, e_ns = row.start_ns, row.end_ns
        min_ns = s_ns if min_ns is None else min(min_ns, s_ns)
        max_ns = max(max_ns, e_ns)
        oid = str(idx)
        intervals.append(ObservedInterval(
            occurrence_id=oid, stream=row.stream, stream_index=row.stream_index,
            start_ns=s_ns, end_ns=e_ns, ordinal=row.ordinal,
            label=row.logical_role or row.ascend_kernel or row.op_id,
            replica=int(row.occurrence.replica),
        ))
        preds[oid] = tuple(occ_to_id[p] for p in row.predecessors if p in occ_to_id)
    start_i = min_ns if min_ns is not None else 0
    step_span_ns = max(0, max_ns - start_i)
    res = attribute_stream0_intervals(intervals, start_ns=start_i, terminal_ns=max_ns, causal_preds=preds)
    spans_ns: dict[str, int] = defaultdict(int)
    out_rows: list[OperatorExportRow] = []
    total_exposed_ns = 0
    for idx, row in enumerate(rows):
        oid = str(idx)
        iv = intervals[idx]
        iv_dur_ns = iv.end_ns - iv.start_ns
        dur_ns = row.dur_ns
        exp_ns = max(0, int(res.exposed_ns_by_op.get(oid, 0)))
        total_exposed_ns += exp_ns
        exp_us = float(exp_ns) / NS_PER_US
        fully_hidden = (iv_dur_ns > 0 or dur_ns > 0) and exp_ns == 0
        masker = res.masked_by.get(oid, "") if (iv_dur_ns > exp_ns) else ""
        b_disp = f"Overlapped by {masker} (0 exposed)" if (fully_hidden and masker) else row.bound_display
        out_rows.append(replace(
            row,
            exposed_ns=exp_ns,
            exposed_dur_us=exp_us,
            is_overlapped=fully_hidden,
            masked_by=masker,
            gap_us=0.0 if fully_hidden else max(0.0, row.dur_us - row.l_star_lean_us),
            gap_ratio=Metric.present(row.dur_us / row.l_star_lean_us) if not fully_hidden and row.l_star_lean_us > 0.0 else Metric.not_applicable(),
            bound_display=b_disp,
        ))
        spans_ns[row.archetype_id] += exp_ns
    idle_or_wait_ns = max(0, step_span_ns - total_exposed_ns)
    updated_archs = tuple(
        replace(
            a,
            single_span_us=float(spans_ns[a.archetype_id]) / (NS_PER_US * float(max(1, a.repeat_count))),
        )
        for a in archetypes
    )
    return out_rows, updated_archs, step_span_ns, idle_or_wait_ns


def _project_origin_exposure(
    rows: Sequence[OperatorExportRow],
    archetypes: Sequence[LayerArchetypeSpec],
    origin: EvaluatedOriginReceipt,
) -> tuple[list[OperatorExportRow], tuple[LayerArchetypeSpec, ...], int, int]:
    spans_ns: defaultdict[str, int] = defaultdict(int)
    projected: list[OperatorExportRow] = []
    for row in rows:
        spans_ns[row.archetype_id] += row.exposed_ns
        if row.dur_ns > 0 and row.exposed_ns == 0:
            row = replace(row, is_overlapped=True, gap_us=0.0, gap_ratio=Metric.not_applicable())
        projected.append(row)
    updated_archs = tuple(
        replace(arch, single_span_us=spans_ns[arch.archetype_id] / (NS_PER_US * max(1, arch.repeat_count)))
        for arch in archetypes
    )
    summary = origin.summary
    span_ns = summary.step_span_ns or round(summary.step_span_us * NS_PER_US)
    return projected, updated_archs, span_ns, summary.idle_or_wait_ns


_DRAFT_STEP_PREFIX_RE = re.compile(r"^draft(\d+)\.")
_REWRITE_FORMULA_MIN_PARTS = 3


def _collect_draft_proposal_steps(rows: Sequence[OperatorExportRow]) -> tuple[int, ...]:
    steps: set[int] = set()
    for row in rows:
        if row.model_scope == "draft":
            m_step = _DRAFT_STEP_PREFIX_RE.match(row.op_id)
            if m_step is not None:
                steps.add(int(m_step.group(1)))
    return tuple(sorted(steps))


def _per_layer_timing_key(
    row: OperatorExportRow,
    multi_draft_step: bool,
) -> tuple[str, int] | None:
    if row.archetype_id in {"target_embed", "target_tail"}:
        return (row.archetype_id, -1)
    layer = _slot_value(row.layer)
    if row.model_scope == "draft":
        m_step = _DRAFT_STEP_PREFIX_RE.match(row.op_id)
        step_suffix = f"_step{m_step.group(1)}" if (multi_draft_step and m_step is not None) else ""
        if row.archetype_id == "draft_context_kv" and layer is not None and layer >= 0:
            return (f"draft_context_kv{step_suffix}", int(layer))
        if row.archetype_id == "draft_arch_0" and layer is not None and layer >= 0:
            return (f"draft{step_suffix}", int(layer))
        if row.archetype_id in {"draft_pre", "draft_tail"}:
            return (f"{row.archetype_id}{step_suffix}", -1)
        return None
    if layer is not None and layer >= 0:
        return (row.model_scope, int(layer))
    return None


def _micro_collapsed_site(row: OperatorExportRow) -> str:
    match = _RECURRENT_MICRO_PATTERN.match(row.op_id)
    if match is None and row.archetype_id == "target_tail":
        match = _RECOVER_SSM_MICRO_PATTERN.match(row.op_id)
    if match is None:
        return ""
    collapsed_id = f"{match.group(1)}.{match.group(2)}" if match.group(1) else str(match.group(2))
    return strip_op_prefix(collapsed_id)


_TraceSite = tuple[int, int, int | None, str]
_TraceTiming = tuple[int, int, int, int, float | None]


class _LayerTiming(TypedDict):
    start_us: float
    end_us: float
    span_us: float
    ops: dict[str, tuple[float, float]]
    trace_sites: dict[_TraceSite, _TraceTiming]
    ops_exposed: dict[str, float]
    ops_lstar: dict[str, float]
    ops_dur_ns: dict[str, int]
    ops_exposed_ns: dict[str, int]
    ops_lstar_ns: dict[str, int]
    ops_work: dict[str, tuple[float, ...]]
    ops_bound: dict[str, OccurrenceBound]
    residual_block_size: int


def _extract_per_layer_timings(
    rows: Sequence[OperatorExportRow],
    layer_plans: Sequence[LayerPlan] = (),
    *,
    demands_ns: Sequence[Mapping[str, int]] = (),
) -> dict[tuple[str, int], _LayerTiming]:
    """[Cohesive-Pipeline] Capture native layer and proposal timing and work before trace replay."""
    block_by_layer = {
        int(lp.index): int(lp.residual_block_size or 0)
        for lp in layer_plans
    }
    has_demands = len(demands_ns) == len(rows) and len(rows) > 0
    multi_draft_step = len(_collect_draft_proposal_steps(rows)) > 1
    by_layer: dict[tuple[str, int], list[tuple[OperatorExportRow, Mapping[str, int] | None]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        key = _per_layer_timing_key(row, multi_draft_step)
        if key is not None:
            by_layer[key].append((row, demands_ns[idx] if has_demands else None))
    out: dict[tuple[str, int], _LayerTiming] = {}
    for key, l_items in by_layer.items():
        min_s = min(r.start_us for r, _ in l_items)
        max_e = max(r.end_us for r, _ in l_items)
        op_map: dict[str, tuple[float, float]] = {}
        trace_sites: dict[_TraceSite, _TraceTiming] = {}
        op_exp_map: dict[str, float] = {}
        op_lstar_map: dict[str, float] = {}
        op_dur_ns_map: dict[str, int] = {}
        op_exp_ns_map: dict[str, int] = {}
        op_lstar_ns_map: dict[str, int] = {}
        op_work_map: dict[str, tuple[float, ...]] = {}
        op_bound_map: dict[str, OccurrenceBound] = {}
        micro_groups: dict[
            str,
            list[tuple[OperatorExportRow, int, int, int, Mapping[str, int] | None]],
        ] = defaultdict(list)
        for r, r_dem in l_items:
            sites = [strip_op_prefix(r.op_id)]
            if r.op_id.startswith("rewrite:") and r.absorbed_source_ops:
                sites.append(
                    "rewrite_fused:" + "+".join(strip_op_prefix(src) for src in r.absorbed_source_ops)
                )
            dur_u = max(0.0, r.dur_us)
            exp_u = 0.0 if r.is_overlapped else max(0.0, r.exposed_dur_us)
            ls_u = 0.0 if r.is_overlapped else max(0.0, r.l_star_lean_us)
            has_endpoints = r.start_us > 0.0 or r.end_us > 0.0
            dur_ns_v = (
                int(r.dur_ns)
                if int(r.dur_ns) > 0
                else max(0, int(round(dur_u * NS_PER_US)))
            )
            exp_ns_v = int(r.exposed_ns) or max(0, int(round(exp_u * NS_PER_US)))
            if r.is_overlapped or (dur_ns_v == 0 and has_endpoints and not r.exposed_ns):
                exp_ns_v = 0
            ls_ns_v = (
                0 if r.is_overlapped
                else (int(r.l_star_ns) if int(r.l_star_ns) > 0 else max(0, int(round(ls_u * NS_PER_US))))
            )
            micro_site = _micro_collapsed_site(r)
            if micro_site:
                micro_groups[micro_site].append((r, dur_ns_v, exp_ns_v, ls_ns_v, r_dem))
            work_tup = (
                float(r.flops), float(r.vector_ops),
                float(r.hbm_read_bytes), float(r.hbm_write_bytes), float(r.hbm_total_bytes),
                float(r.mte2_bytes), float(r.mte3_bytes), float(r.fixpipe_bytes),
                float(r.link_bytes), float(r.cube_peak_flops_per_s),
            )
            for site in sites:
                occ = r.occurrence
                trace_sites[occ.replica, occ.stage, _slot_value(occ.rank), site] = (
                    r.start_ns, r.end_ns, exp_ns_v, r.l_star_ns, r.vec_mfu_pct.value if r.vec_mfu_pct.status == "present" else None,
                )
                if site in op_map:
                    continue
                op_map[site] = (max(0.0, r.start_us - min_s), dur_u)
                op_exp_map[site] = exp_u
                op_lstar_map[site] = ls_u
                op_dur_ns_map[site] = dur_ns_v
                op_exp_ns_map[site] = exp_ns_v
                op_lstar_ns_map[site] = ls_ns_v
                op_work_map[site] = work_tup
                op_bound_map[site] = OccurrenceBound(
                    r.l_star_lean_us, r.gap_us, r.gap_ratio, r.dominant_bound, r.bound_display,
                )
        for micro_site, m_items in micro_groups.items():
            if not m_items or (micro_site in op_map and len(m_items) <= 1):
                continue
            m_start = min(mr.start_us for mr, _, _, _, _ in m_items)
            m_dur_ns = sum(d_ns for _, d_ns, _, _, _ in m_items)
            m_exp_ns = sum(e_ns for _, _, e_ns, _, _ in m_items)
            is_recover_tail = (
                key == ("target_tail", -1)
                and _RECOVER_SSM_MICRO_PATTERN.match(m_items[0][0].op_id) is not None
            )
            call_count = sum(max(1, int(mr.repeat_count)) for mr, _, _, _, _ in m_items)
            denom_us = float(call_count) * NS_PER_US if is_recover_tail else NS_PER_US
            w_inv = (1.0 / float(call_count)) if is_recover_tail else 1.0
            m_cube_pk = _harmonic_cube_peak_rate(
                [(float(mr.flops) * float(max(1, int(mr.repeat_count)) if is_recover_tail else 1), float(mr.cube_peak_flops_per_s)) for mr, _, _, _, _ in m_items],
                float(m_items[0][0].cube_peak_flops_per_s),
            )
            op_map[micro_site] = (max(0.0, m_start - min_s), float(m_dur_ns) / denom_us)
            op_exp_map[micro_site] = float(m_exp_ns) / denom_us
            op_dur_ns_map[micro_site] = m_dur_ns
            op_exp_ns_map[micro_site] = m_exp_ns
            op_work_map[micro_site] = (
                sum(float(mr.flops) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.vector_ops) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.hbm_read_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.hbm_write_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.hbm_total_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.mte2_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.mte3_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.fixpipe_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                sum(float(mr.link_bytes) * (float(max(1, int(mr.repeat_count))) if is_recover_tail else 1.0) for mr, _, _, _, _ in m_items) * w_inv,
                m_cube_pk,
            )
            fully_hidden = m_dur_ns > 0 and m_exp_ns == 0
            if fully_hidden:
                m_ls_ns: int | None = 0
            elif has_demands:
                m_ls_ns = int(max(
                    (
                        sum(int(m_dem.get(name, 0)) for _, _, _, _, m_dem in m_items if m_dem is not None)
                        for name in CERT_RESOURCE_NAMES
                    ),
                    default=0,
                ))
            else:
                m_ls_ns = m_items[0][3] if len(m_items) == 1 else None
            if m_ls_ns is not None:
                op_lstar_map[micro_site] = float(m_ls_ns) / denom_us
                op_lstar_ns_map[micro_site] = m_ls_ns
                micro_lstar = op_lstar_map[micro_site]
                micro_duration = op_map[micro_site][1]
                owner = m_items[0][0]
                op_bound_map[micro_site] = OccurrenceBound(
                    micro_lstar, 0.0 if fully_hidden else max(0.0, micro_duration - micro_lstar),
                    (Metric.unobserved() if (raw_gap_ratio := micro_duration / micro_lstar) is None else Metric.present(raw_gap_ratio)) if micro_lstar else (Metric.unobserved()),
                    owner.dominant_bound, owner.bound_display,
                )
            else:
                op_lstar_map.pop(micro_site, None)
                op_lstar_ns_map.pop(micro_site, None)
        out[key] = {
            "start_us": min_s,
            "end_us": max_e,
            "span_us": max(0.0, max_e - min_s),
            "ops": op_map,
            "trace_sites": trace_sites,
            "ops_exposed": op_exp_map,
            "ops_lstar": op_lstar_map,
            "ops_dur_ns": op_dur_ns_map,
            "ops_exposed_ns": op_exp_ns_map,
            "ops_lstar_ns": op_lstar_ns_map,
            "ops_work": op_work_map,
            "ops_bound": op_bound_map,
            "residual_block_size": block_by_layer.get(key[1], 0) if key[0] == "target" else 0,
        }
    return out


def _aggregate_bundle_cohort_rows(
    rows: Sequence[OperatorExportRow],
    demands_ns: Sequence[dict[str, int]],
    archetypes: Sequence[LayerArchetypeSpec],
    *,
    layer_plans: Sequence[LayerPlan] = (),
    total_target_layers: int = 0,
) -> tuple[list[OperatorExportRow], list[dict[str, int]], tuple[LayerArchetypeSpec, ...]]:
    """Read-only display folding preserving exact integer-ns group totals (never re-certifies)."""
    if not rows:
        return [], [], tuple(archetypes)
    block_by_layer = {
        int(lp.index): int(lp.residual_block_size or 0)
        for lp in layer_plans
    }
    groups: OrderedDict[tuple[str, int, int, int | None, str], list[tuple[OperatorExportRow, dict[str, int]]]] = OrderedDict()
    for row, dem in zip(rows, demands_ns, strict=True):
        if row.op_id.startswith("rewrite:") and row.absorbed_source_ops:
            site = "rewrite_fused:" + "+".join(
                strip_op_prefix(src) for src in row.absorbed_source_ops
            )
        else:
            site = strip_op_prefix(row.op_id)
        occ = row.occurrence
        groups.setdefault((row.archetype_id, int(occ.replica), int(occ.stage), _slot_value(occ.rank), site), []).append((row, dem))

    folded_rows: list[OperatorExportRow] = []
    folded_demands: list[dict[str, int]] = []
    arch_exposed_ns: dict[str, int] = defaultdict(int)
    for (arch_id, _rep_i, _stg_i, _rk_i, _site), members in groups.items():
        rep = members[0][0]
        cnt = sum(max(1, int(m[0].repeat_count)) for m in members)
        tot_dur_us = sum(
            float(m[0].dur_us) * float(max(1, int(m[0].repeat_count)))
            for m in members
        )
        tot_dur_ns = max(0, int(round(tot_dur_us * NS_PER_US)))
        tot_exp_ns = sum(int(m[0].exposed_ns) for m in members)
        tot_lstar_ns = sum(int(m[0].l_star_ns) for m in members)
        sum_dem = {name: sum(int(m[1].get(name, 0)) for m in members) for name in CERT_RESOURCE_NAMES}
        inv = 1.0 / float(max(1, cnt))
        avg_dur_us = tot_dur_us * inv
        avg_exp_us = float(tot_exp_ns) * inv / NS_PER_US
        avg_lstar_us = float(tot_lstar_ns) * inv / NS_PER_US
        fully_hidden = tot_dur_ns > 0 and tot_exp_ns == 0
        layer_idxs = [m[0].layer.value for m in members if m[0].layer.present]
        durs_us = [float(m[0].dur_us) for m in members if m[0].layer.present]
        blk_sz = block_by_layer.get(layer_idxs[0], 0) if layer_idxs else 0
        depth_note = format_attnres_depth_note(
            rep.op_id, layer_idxs, durs_us, blk_sz,
            total_target_layers=total_target_layers, family=rep.family,
        )
        role_txt = rep.logical_role
        if depth_note and depth_note not in role_txt:
            role_txt = f"{role_txt} [{depth_note}]" if role_txt else depth_note
        eff: float | None
        if avg_dur_us > 0.0 and avg_lstar_us > 0.0:
            eff = min(1.0, avg_lstar_us / avg_dur_us)
        else:
            eff = rep.roofline_efficiency.value if rep.roofline_efficiency.status == "present" else None
        agg_cube_peak = _harmonic_cube_peak_rate(
            [(float(m[0].flops) * float(max(1, int(m[0].repeat_count))), float(m[0].cube_peak_flops_per_s)) for m in members],
            rep.cube_peak_flops_per_s,
        )
        folded_rows.append(replace(
            rep,
            ordinal=len(folded_rows),
            repeat_count=cnt,
            dur_us=avg_dur_us,
            exposed_dur_us=0.0 if fully_hidden else avg_exp_us,
            dur_ns=tot_dur_ns,
            exposed_ns=tot_exp_ns,
            host_bubble_ns=sum(row.host_bubble_ns for row, _ in members),
            l_star_ns=tot_lstar_ns,
            l_star_lean_us=avg_lstar_us,
            gap_us=0.0 if fully_hidden else max(0.0, avg_dur_us - avg_lstar_us),
            gap_ratio=Metric.present(avg_dur_us / avg_lstar_us) if not fully_hidden and avg_lstar_us > 0.0 else Metric.not_applicable(),
            roofline_efficiency=Metric.present(eff) if eff is not None else Metric.not_applicable(),
            is_overlapped=fully_hidden,
            flops=sum(float(m[0].flops) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            cube_peak_flops_per_s=agg_cube_peak,
            vector_ops=sum(float(m[0].vector_ops) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            hbm_read_bytes=sum(float(m[0].hbm_read_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            hbm_write_bytes=sum(float(m[0].hbm_write_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            hbm_total_bytes=sum(float(m[0].hbm_total_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            mte2_bytes=sum(float(m[0].mte2_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            mte3_bytes=sum(float(m[0].mte3_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            fixpipe_bytes=sum(float(m[0].fixpipe_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            link_bytes=sum(float(m[0].link_bytes) * float(max(1, int(m[0].repeat_count))) for m in members) * inv,
            logical_role=role_txt,
        ))
        folded_demands.append(sum_dem)
        arch_exposed_ns[arch_id] += tot_exp_ns

    updated_archs = tuple(
        replace(
            a,
            single_span_us=float(arch_exposed_ns[a.archetype_id]) / (NS_PER_US * float(max(1, a.repeat_count))),
        )
        for a in archetypes
    )
    return folded_rows, folded_demands, updated_archs


def _reconcile_draft_schedule_repeats(
    archetypes: Sequence[LayerArchetypeSpec],
    full_schedule: Sequence[TraceScheduleEntry],
    rows: Sequence[OperatorExportRow],
    *,
    draft_steps: Sequence[int] = (),
) -> tuple[tuple[LayerArchetypeSpec, ...], tuple[TraceScheduleEntry, ...]]:
    """Align multi-step MTP draft archetype repeat counts & per-proposal execution order."""
    if len(draft_steps) > 1:
        active_draft_aids = {r.archetype_id for r in rows if r.model_scope == "draft"}
        non_draft_prefix: list[TraceScheduleEntry] = []
        draft_template: list[TraceScheduleEntry] = []
        non_draft_suffix: list[TraceScheduleEntry] = []
        seen_draft = False
        for entry in full_schedule:
            if entry.scope == "draft":
                seen_draft = True
                if entry.archetype_id in active_draft_aids:
                    draft_template.append(entry)
            elif seen_draft:
                non_draft_suffix.append(entry)
            else:
                non_draft_prefix.append(entry)
        expanded_draft = [
            TraceScheduleEntry(e.archetype_id, e.scope, f"{e.label} [Step {step_i}]", e.full_layer_index)
            for step_i in draft_steps
            for e in draft_template
        ]
        sched_counts = Counter(e.archetype_id for e in expanded_draft)
        updated_archs: list[LayerArchetypeSpec] = []
        for arch in archetypes:
            cnt = sched_counts[arch.archetype_id]
            if arch.scope == "draft" and cnt > arch.repeat_count:
                new_title = re.sub(r"\(×\d+\)", f"(×{cnt})", arch.title)
                arch = replace(arch, repeat_count=cnt, title=new_title)
            updated_archs.append(arch)
        return tuple(updated_archs), tuple([*non_draft_prefix, *expanded_draft, *non_draft_suffix])

    max_rep_by_arch: dict[str, int] = {}
    for row in rows:
        aid = row.archetype_id
        max_rep_by_arch[aid] = max(max_rep_by_arch.get(aid, 0), max(1, int(row.repeat_count)))
    updated_archs = []
    expanded_targets: dict[str, int] = {}
    for arch in archetypes:
        if arch.scope == "draft" and arch.archetype_id in {"draft_arch_0", "draft_context_kv"}:
            actual = max_rep_by_arch.get(arch.archetype_id, arch.repeat_count)
            if actual > arch.repeat_count:
                new_title = re.sub(r"\(×\d+\)", f"(×{actual})", arch.title)
                arch = replace(arch, repeat_count=actual, title=new_title)
                expanded_targets[arch.archetype_id] = actual
        updated_archs.append(arch)
    if not expanded_targets:
        return tuple(updated_archs), tuple(full_schedule)
    expanded_sched: list[TraceScheduleEntry] = []
    idx = 0
    sched_list = list(full_schedule)
    while idx < len(sched_list):
        entry = sched_list[idx]
        target_rep = expanded_targets.get(entry.archetype_id)
        if target_rep is not None and target_rep > 0:
            block = [entry]
            scan = idx + 1
            while scan < len(sched_list) and sched_list[scan].archetype_id == entry.archetype_id:
                block.append(sched_list[scan])
                scan += 1
            if target_rep > len(block) and target_rep % len(block) == 0:
                steps = target_rep // len(block)
                expanded_sched.extend(
                    replace(blk_e, label=f"{blk_e.label} [Step {step_i}]") if steps > 1 else blk_e
                    for step_i in range(steps) for blk_e in block
                )
                idx = scan
                continue
        expanded_sched.append(entry)
        idx += 1
    return tuple(updated_archs), tuple(expanded_sched)


def _reorder_rows_by_archetype(
    rows: Sequence[OperatorExportRow],
    archetypes: Sequence[LayerArchetypeSpec],
) -> list[OperatorExportRow]:
    arch_order = {arch.archetype_id: idx for idx, arch in enumerate(archetypes)}

    def order(row: OperatorExportRow) -> tuple[int, int]:
        return arch_order.get(row.archetype_id, ARCHETYPE_ORDER_FALLBACK), row.ordinal

    return [replace(row, ordinal=index) for index, row in enumerate(sorted(rows, key=order))]


def _compute_network_efficiency_summary(
    rows: Sequence[OperatorExportRow],
    step_span_us: float,
    peaks: _StagePeaks,
    *,
    active_stage_count: int = 1,
    peaks_by_stage: Mapping[int, _StagePeaks] | None = None,
) -> tuple[float, float, float, float, float]:
    """Seal utilization for legacy replay steps without an evaluated origin."""
    tot_link = sum(r.link_bytes * r.repeat_count for r in rows)
    step_s = max(step_span_us / US_PER_SECOND, MIN_POSITIVE_SECONDS)
    stage_step_s = step_s * float(max(1, int(active_stage_count)))
    default_dt = str(peaks.get("default_dtype") or "").strip()
    cube_peak = _die_cube_peak_rate(peaks["die"], default_dt, default_dt)
    vec_peak = float(peaks.get("vector_peak_ops_per_s") or 0.0)
    hbm_peak = float(peaks.get("hbm_peak_bytes_per_s") or 0.0)
    link_peak = float(peaks.get("link_peak_bytes_per_s") or 0.0)
    stage_peaks_map = peaks_by_stage or {}

    cube_busy_s = 0.0
    vec_busy_s = 0.0
    hbm_busy_s = 0.0
    for r in rows:
        st_peaks = stage_peaks_map.get(int(r.occurrence.stage), peaks)
        op_peak = r.cube_peak_flops_per_s if r.cube_peak_flops_per_s > 0.0 else cube_peak
        st_vec = float(st_peaks.get("vector_peak_ops_per_s") or vec_peak)
        st_hbm = float(st_peaks.get("hbm_peak_bytes_per_s") or hbm_peak)
        cube_busy_s += (r.flops * r.repeat_count) / op_peak if op_peak > 0.0 else 0.0
        vec_busy_s += (r.vector_ops * r.repeat_count) / st_vec if st_vec > 0.0 else 0.0
        hbm_busy_s += (r.hbm_total_bytes * r.repeat_count) / st_hbm if st_hbm > 0.0 else 0.0
    cube_mfu = min(100.0, 100.0 * cube_busy_s / stage_step_s)
    vec_mfu = min(100.0, 100.0 * vec_busy_s / stage_step_s)
    hbm_mbu = min(100.0, 100.0 * hbm_busy_s / stage_step_s)
    link_util = min(100.0, 100.0 * (tot_link / step_s) / link_peak) if link_peak > 0.0 else 0.0
    tot_l_star = sum(r.l_star_lean_us * r.repeat_count for r in rows)
    net_roof = min(100.0, 100.0 * tot_l_star / step_span_us) if step_span_us > 0.0 else 0.0
    return cube_mfu, vec_mfu, hbm_mbu, link_util, net_roof


def _bottleneck_mix(rows: Sequence[OperatorExportRow]) -> dict[str, dict[str, float]]:
    by_bound_dur: dict[str, float] = defaultdict(float)
    by_bound_cnt: dict[str, int] = defaultdict(int)
    by_bound_eff: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_bound_dur[r.dominant_bound] += r.exposed_dur_us * r.repeat_count
        by_bound_cnt[r.dominant_bound] += r.repeat_count
        if r.roofline_efficiency.status == "present":
            by_bound_eff[r.dominant_bound].append(r.roofline_efficiency.value)

    total_scaled_dur = sum(by_bound_dur.values())
    bottleneck_mix: dict[str, dict[str, float]] = {}
    for b_key in ("memory_bound", "cube_bound", "vector_bound", "link_bound", "host_h2d_bound", "launch_bound"):
        dur_b = by_bound_dur.get(b_key, 0.0)
        effs = by_bound_eff.get(b_key, [])
        bottleneck_mix[b_key] = {
            "count": float(by_bound_cnt.get(b_key, 0)),
            "duration_us": dur_b,
            "share_pct": (_PERCENT * dur_b / total_scaled_dur) if total_scaled_dur > 0.0 else 0.0,
            "roofline_eff_pct": (sum(effs) / len(effs) * _PERCENT) if effs else 0.0,
        }
    return bottleneck_mix


def _finalize_ranked_rows(
    rows: Sequence[OperatorExportRow], observations_path: str | Path | None,
    origin: EvaluatedOriginReceipt | None, plan: PhysicalKernelPlan | None,
) -> tuple[tuple[OperatorExportRow, ...], list[int], ReconciliationSummary | None]:
    def rank_key(index: int) -> tuple[float, float, int]:
        row = rows[index]
        ratio = row.gap_ratio
        return -(row.gap_us * row.repeat_count), -ratio.value if ratio.status == "present" else 0.0, row.ordinal

    rank_order = sorted(range(len(rows)), key=rank_key)
    rank_by_idx = {idx: pos + 1 for pos, idx in enumerate(rank_order)}
    ranked = tuple(replace(row, gap_radar_rank=rank_by_idx[idx]) for idx, row in enumerate(rows))
    if observations_path is None:
        return ranked, rank_order, None
    if origin is None or plan is None:
        raise ModelingError("reconciliation_requires_evaluated_origin_and_plan")
    path = Path(observations_path)
    runtime = require_reconciliation_runtime()
    observed = runtime.read_kernel_details(path)
    physical = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    by_occ = {(row.occurrence.replica, row.occurrence.stage, _slot_value(row.occurrence.rank), row.op_id): idx
              for idx, row in enumerate(ranked)}
    def kernel_start(op: EvaluatedKernelReceipt) -> int:
        return op.start_ns

    predicted = tuple(sorted((op for op in origin.kernels if op.occurrence_key in by_occ), key=kernel_start))
    regions = {op.occurrence_key: ranked[by_occ[op.occurrence_key]].subgraph_region or None for op in predicted}
    matches = runtime.align_for_origin(predicted, physical, observed, regions)
    measurements = tuple(KernelObservationRow(
        idx, row.name, row.kernel_type, row.core_type or "", row.start_ns / NS_PER_US, row.duration_us,
        str(row.stream_id), str(row.task_id), input_dtypes=";".join(row.input_dtypes),
    ) for idx, row in enumerate(observed))
    result = list(ranked)
    errors = []
    sim_us = measured_us = 0.0
    for source, target in matches.items():
        idx = by_occ[predicted[source].occurrence_key]
        row, measurement = ranked[idx], measurements[target]
        ape, _ = error_percent(row.dur_us, measurement.duration_us)
        if ape is not None:
            errors.append(ape)
        sim_us += row.dur_us
        measured_us += measurement.duration_us
        result[idx] = replace(row, measured_kernels=(measurement,), measured_sum_us=Metric.present(measurement.duration_us),
                              ape_pct=Metric.present(ape) if ape is not None else Metric.unobserved(), binding_state=BINDING_STATE_MEASURED)
    used = set(matches.values())
    unmatched = tuple(row for idx, row in enumerate(measurements) if idx not in used)
    return tuple(result), rank_order, ReconciliationSummary(
        path.name, len(rows), len(matches), len(observed), len(matches), unmatched, sim_us,
        measured_us, sum(row.duration_us for row in unmatched), (Metric.unobserved() if (raw_median_ape_pct := median(errors)) is None else Metric.present(raw_median_ape_pct)) if errors else (Metric.unobserved()),
        Metric.unobserved(), 0, Metric.unobserved(),
    )


def _resolve_op_submodule(
    rec: _OperatorLabel, struct_node: Mapping[str, PlainJsonValue] | None, lp: LayerPlan | None, arch_scope: str,
) -> str:
    if isinstance(struct_node, Mapping):
        raw_sub = str(struct_node.get("submodule") or "").strip()
        if raw_sub in CANONICAL_EXPORT_SUBMODULES:
            return raw_sub
    return classify_submodule(
        rec["op_id"], rec["family"], rec["recipe"],
        layer_attention=lp.attention if lp is not None else ("mla" if arch_scope == "draft" else ""),
        layer_ffn=lp.ffn if lp is not None else ("dense" if arch_scope == "draft" else ""),
    )


def _extract_work_items(
    work_items: Sequence[WorkItem],
) -> tuple[float, tuple[tuple[str, float], ...], float, float, float, float, float]:
    """Read exact resource work totals from ``OperatorSequenceRow.work``."""
    totals: dict[str, float] = defaultdict(float)
    m_flops: list[tuple[str, float]] = []
    for item in work_items:
        resource = item.resource.strip().lower()
        if item.amount <= 0.0:
            continue
        totals[resource] += item.amount
        if resource == "cube" and item.dtype.present and item.dtype.value:
            m_flops.append((item.dtype.value, item.amount))
    return (
        totals["cube"], tuple(m_flops), totals["vector"], totals["hbm"],
        totals["mte2"], totals["mte3"], totals["link"],
    )


def _inherit_fused_submodule(
    absorbed: Sequence[str],
    op_spec_by_key: Mapping[tuple[int, str], OpSpec],
    struct_by_occ: _Structure,
    lp: LayerPlan | None,
    arch_scope: str,
    *,
    replica: int = 0,
    stage: int = 0,
) -> str:
    """Resolve fused op submodule read-only from its absorbed source operators."""
    fallback = ""
    for src in absorbed:
        s_spec = op_spec_by_key.get((int(replica), src))
        s_node = struct_by_occ.get((int(replica), int(stage), src))
        s_rec: _OperatorLabel = {
            "op_id": src,
            "family": s_spec.family if s_spec is not None else "",
            "recipe": s_spec.recipe if s_spec is not None else "",
        }
        cand = _resolve_op_submodule(s_rec, s_node, lp, arch_scope)
        if not fallback:
            fallback = cand
        if cand != SUB_ATTN_RES:
            return cand
    return fallback


def _pipeline_map_from_eval(step_eval: StepEvaluation | None) -> dict[OpOccurrence, FusedPipelineDescriptor]:
    if step_eval is None:
        return {}
    return {
        p.owner: p
        for p in (step_eval.pipelines or ())
        if p.absorbed_source_op_ids
    }


def _resolve_replay_work_metrics(
    rec: _RawRecord,
    spec: OpSpec | None,
) -> tuple[float, Sequence[tuple[str, float]], float, float, float, float, float, float, float, float, float, float, float]:
    """Retain occurrence work independently of the directional HBM receipt."""
    work_items = rec["work"]
    flops = float((spec.flops if spec is not None else 0.0) or 0.0)
    matrix_flops: tuple[tuple[str, float], ...] = _normalize_matrix_flops(
        tuple((item.dtype.value, item.flops) for item in spec.matrix_flops_typed) if spec is not None else None
    )
    vec_ops = float((spec.vector_ops if spec is not None else 0.0) or 0.0)
    link_bytes = float((spec.link_bytes if spec is not None else 0.0) or 0.0)
    hbm_r, hbm_w, hbm_tot, mte2, mte3, fixpipe, l2_hit = _hbm_read_write_l2(spec, work_items=work_items)
    h2d_bytes, d2h_bytes = _extract_op_host_transfer_bytes(spec, work_items=work_items)
    use_fallback = (
        spec is None
        or (
            flops == 0.0
            and vec_ops == 0.0
            and hbm_tot == 0.0
            and link_bytes == 0.0
            and h2d_bytes == 0.0
            and d2h_bytes == 0.0
        )
    )
    if use_fallback:
        flops, matrix_flops, vec_ops, w_hbm, mte2, mte3, link_bytes = _extract_work_items(work_items)
        if hbm_tot == 0.0:
            hbm_tot = w_hbm
            hbm_r, hbm_w = hbm_tot, 0.0
    elif not matrix_flops and work_items:
        matrix_flops = _extract_work_items(work_items)[1]
    return (
        flops, matrix_flops, vec_ops, link_bytes, hbm_r, hbm_w, hbm_tot,
        mte2, mte3, fixpipe, l2_hit, h2d_bytes, d2h_bytes,
    )


def _native_binding_from_pipeline(pipe: FusedPipelineDescriptor | None) -> dict[str, str | SourceRef | bool | None] | None:
    """Extract verified native kernel boundary metadata from a finalized ``FusedPipelineDescriptor``."""
    if pipe is None:
        return None
    impl = str(pipe.implementation or "").strip()
    if not impl or impl.startswith((_REWRITE_FORMULA_PREFIX, "rewrite_")):
        return None
    src = pipe.sources[0] if pipe.sources else None
    low = impl.lower()
    if low.startswith(CANN_ENTRY_PREFIX):
        return {
            "symbol": impl, "backend": CANN_API_BACKEND, "readiness": "shipping",
            "source": src, "preserve_symbol": True,
        }
    if low.startswith("hccl"):
        return {
            "symbol": impl, "backend": "hccl_mc2", "readiness": "shipping",
            "source": src, "preserve_symbol": True,
        }
    if low.startswith("catlass."):
        return {"symbol": impl, "backend": "catlass", "source": src, "preserve_symbol": True}
    if low.startswith("dsl."):
        return {"symbol": impl, "backend": "tilelang", "source": src, "preserve_symbol": True}
    if ":" not in impl:
        return {"symbol": impl, "source": src, "preserve_symbol": True}
    return None


def _resolve_row_fusion_binding(
    rec: _RawRecord,
    desc: AscendKernelDescriptor,
    pipe: FusedPipelineDescriptor | None,
    spec: OpSpec | None,
    absorbed: Sequence[str],
) -> tuple[str, str, str, bool, str, bool, str]:
    """Project read-only binding state and kernel identity for fused rewrite pipelines."""
    pipe_impl = str(pipe.implementation or "") if pipe is not None else ""
    is_unbound_fused = bool(
        pipe_impl.startswith(_REWRITE_FORMULA_PREFIX)

    )
    is_unbound_ext = bool(
        spec is not None and spec.source_boundary == "call" and desc.needs_new_kernel
        and not desc.is_shipping_abi
    )
    binding: Slot[str] = spec.execution.lowering.binding_state if spec is not None else EMPTY_SLOT
    binding_state = binding.value_or("")
    op_binding = binding_state or (
        BINDING_STATE_UNBOUND_FORMULA if (is_unbound_fused or is_unbound_ext) else BINDING_STATE_BOUND
    )
    ascend_kernel = desc.ascend_kernel
    kernel_status = desc.kernel_status
    needs_new_kernel = desc.needs_new_kernel
    new_kernel_spec = desc.new_kernel_spec
    is_shipping_abi = bool(desc.is_shipping_abi)
    opt_pillar = ""
    if is_unbound_fused:
        if pipe_impl.startswith(_REWRITE_FORMULA_PREFIX):
            parts = pipe_impl.split(":")
            cand = parts[1] if len(parts) >= _REWRITE_FORMULA_MIN_PARTS else parts[-1]
            ascend_kernel = cand or ascend_kernel
        elif ":" in pipe_impl:
            ascend_kernel = pipe_impl.rsplit(":", 1)[-1] or ascend_kernel
        kernel_status = KERNEL_STATUS_NEW_OP
        needs_new_kernel = True
        is_shipping_abi = False
        opt_pillar = "pillar1_fusion"
        if not new_kernel_spec and absorbed:
            new_kernel_spec = f"Fused {len(absorbed)} ops: {', '.join(strip_op_prefix(s) for s in absorbed)}"
    elif pipe is not None and rec["family"] == "rewrite_fused":
        opt_pillar = "pillar1_fusion"
    return op_binding, ascend_kernel, kernel_status, needs_new_kernel, new_kernel_spec, is_shipping_abi, opt_pillar


_ORIGIN_BOUND_LABELS: Mapping[BoundType, str] = MappingProxyType({
    "aic": "cube_bound",
    "aiv": "vector_bound",
    "aicpu": "launch_bound",
    "hbm": "memory_bound",
    "l2": "memory_bound",
    "link": "link_bound",
    "host_dma": "host_h2d_bound",
    "launch": "launch_bound",
    "overlap_wait": "launch_bound",
    "zero_work": "launch_bound",
})


def _origin_cube_peak(
    hardware: ResolvedHardwareEnv, default_dtype: str, work: Sequence[tuple[str, float]] = (),
) -> float:
    aliases = dict(hardware.cube_peak_aliases)
    peaks = dict(hardware.cube_peaks_tflops)
    default = default_dtype.strip().lower().replace("-", "_")
    fallback = peaks.get(aliases.get(default, default))
    pairs = [(amount, peaks[aliases.get(dtype, dtype)] * _FLOPS_PER_TERAFLOP)
             for dtype, amount in work if aliases.get(dtype, dtype) in peaks]
    return _harmonic_cube_peak_rate(pairs, fallback * _FLOPS_PER_TERAFLOP if fallback is not None else 0.0)


def _project_kernel_microarch(row: OriginStepRow) -> KernelMicroarchTelemetry:
    kernel = row.evaluated_kernel
    if kernel.microarch.present:
        return kernel.microarch.value
    schedule = _slot_value(kernel.pipeline_schedule)
    duration_s = kernel.duration_us / US_PER_SECOND
    hbm_bytes = kernel.hbm_total_bytes
    # Seal the achieved rate for the exported resource using evaluated traffic and time.
    bandwidth_bytes = kernel.link_bytes or hbm_bytes
    l2_traffic_bytes = kernel.l2_hit_bytes
    if kernel.l2_miss_bytes.status == "present":
        l2_traffic_bytes += kernel.l2_miss_bytes.value
    return KernelMicroarchTelemetry(
        split_k=0, db_depth=0, aic_aiv_path="",
        sram_high_water_bytes=schedule.sram_peaks_bytes if schedule else (),
        gap_attribution_us=kernel.gap_vs_l_star_us,
        achieved_tflops=kernel.useful_flops / (duration_s * _FLOPS_PER_TERAFLOP) if duration_s else 0.0,
        achieved_bw_gbps=bandwidth_bytes / (duration_s * BYTES_PER_GB) if duration_s else 0.0,
        arithmetic_intensity=kernel.useful_flops / hbm_bytes if hbm_bytes else 0.0,
        roofline_ceiling_us=kernel.l_star_us,
        l2_traffic_bytes=l2_traffic_bytes,
        workspace_bytes=row.physical_kernel.workspace_bytes,
    )


class _OperatorRowFields(TypedDict):
    ordinal: int
    occurrence: OpOccurrence
    op_id: str
    layer: Slot[int]
    layer_label: str
    submodule: str
    family: str
    recipe: str
    implementation: str
    stream: str
    stream_index: int
    task_type: str
    shape: tuple[int, ...]
    dtype: str
    predecessors: tuple[OpOccurrence, ...]
    start_us: float
    end_us: float
    dur_us: float
    start_ns: int
    end_ns: int
    flops: float
    vector_ops: float
    hbm_read_bytes: float
    hbm_write_bytes: float
    hbm_total_bytes: float
    mte2_bytes: float
    mte3_bytes: float
    fixpipe_bytes: float
    link_bytes: float
    l2_hit_pct: float
    dominant_bound: str
    l_star_lean_us: float
    gap_us: float
    gap_ratio: Metric[float]
    gap_radar_rank: int
    roofline_efficiency: Metric[float]
    absorbed_source_ops: tuple[str, ...]
    archetype_id: str
    archetype_title: str
    model_scope: str
    repeat_count: int
    logical_role: str
    ascend_kernel: str
    kernel_backend: str
    kernel_status: str
    source_ref: str
    tensor_contract: str
    exposed_dur_us: float
    cube_peak_flops_per_s: float
    bound_display: str
    needs_new_kernel: bool
    new_kernel_spec: str
    canonical_op_key: str
    semantic_atoms: tuple[str, ...]
    comm_domain_tag: str
    binding_state: str


class _OperatorRowExtras(TypedDict, total=False):
    is_shipping_abi: bool
    dur_ns: int
    exposed_ns: int
    l_star_ns: int
    opt_pillar: str
    kernel_binding: Slot[KernelBinding]
    precision_abi: Slot[TensorPrecisionABI]
    op_spec: Slot[OpSpec]
    h2d_bytes: float
    d2h_bytes: float
    host_node_id: int
    host_root_complex_id: str
    h2d_service_bw_gbps: Metric[float]
    h2d_physical_ceiling_gbps: Metric[float]
    h2d_rate_source: str
    core_type: str
    capture_mode: str
    capture_segment_id: str
    abi_invocation: Slot[AbiInvocationSpec]
    abi_call_signature: str
    abi_signature_digest: str
    microarch: Slot[KernelMicroarchTelemetry]
    pipeline_schedule: Slot[KernelPipelineSchedule]
    host_submit_ns: int
    descriptor_issue_ns: int
    mfu_pct: Metric[float]
    vec_mfu_pct: Metric[float]
    mbu_pct: Metric[float]
    read_mbu_pct: Metric[float]
    write_mbu_pct: Metric[float]
    link_util_pct: Metric[float]
    host_dma_util_pct: Metric[float]
    subgraph_region: str
    sim_aic_mac_ratio: Metric[float]
    sim_aic_mte1_ratio: Metric[float]
    sim_aic_mte2_active_ratio: Metric[float]
    sim_aic_fixpipe_ratio: Metric[float]
    sim_aic_scalar_ratio: Metric[float]
    sim_aiv_vec_ratio: Metric[float]
    sim_aiv_mte2_active_ratio: Metric[float]
    sim_aiv_mte3_ratio: Metric[float]
    flag_wait_ratio: Metric[float]
    cv_sync_wait_ratio: Metric[float]


def _build_prelim_operator_rows(
    filtered_records: Sequence[_RawRecord],
    *,
    eff_case: Case,
    origin: EvaluatedOriginReceipt | None,
    archetypes: Sequence[LayerArchetypeSpec],
    rep_lp_by_idx: Mapping[int, LayerPlan],
    use_archetype_dedup: bool,
    sources_by_occ: Mapping[OpOccurrence, Sequence[SourceRef]],
    struct_by_occ: _Structure,
    subgraph_by_occ: _Structure,
    tail_closure: frozenset[OpOccurrence] = frozenset(),
    pipeline_by_occ: Mapping[OpOccurrence, FusedPipelineDescriptor],
    op_spec_by_key: Mapping[tuple[int, str], OpSpec],
) -> tuple[list[OperatorExportRow], list[dict[str, int]], dict[int, _StagePeaks]]:
    """[Cohesive-Pipeline] Assemble unfolded per-op export rows, physical work, and resource demand vectors."""
    archetypes_by_id = {a.archetype_id: a for a in archetypes}
    target_arch_by_rep_layer = {
        full_idx: a for a in archetypes if a.scope == "target" for full_idx in a.layer_indices
    }
    peaks_by_sr: dict[tuple[int, int], _StagePeaks] = {}
    peaks_by_stage: dict[int, _StagePeaks] = {}
    prelim_rows: list[OperatorExportRow] = []
    demands_ns: list[dict[str, int]] = []
    pipe_map = dict(pipeline_by_occ)
    for rec in filtered_records:
        origin_row = rec["origin_row"]
        peaks: _StagePeaks | None = None
        op_demand: dict[str, int] | None = None
        occ: OpOccurrence = rec["occurrence"]
        spec: OpSpec | None = rec["spec"]
        pipe = pipe_map.get(occ)
        sharding = spec.sharding if spec is not None else None
        pipe_sources = pipe.absorbed_source_op_ids if pipe is not None else ()
        declared_sources = spec.contraction_source_ids if spec is not None else ()
        absorbed = tuple({str(source): None for source in (*pipe_sources, *declared_sources)})
        arch = _assign_op_archetype(
            rec["op_id"], spec, archetypes_by_id, target_arch_by_rep_layer,
            occurrence=occ, tail_closure=tail_closure, absorbed_source_ops=absorbed,
        )
        lp = rep_lp_by_idx.get(arch.rep_layer_index.value) if arch.scope == "target" and arch.rep_layer_index.present else None
        occ_key = (int(occ.replica), int(occ.stage), rec["op_id"])
        s_node = struct_by_occ.get(occ_key)
        sg_info = subgraph_by_occ.get(occ_key)
        layer_idx = extract_layer_index(rec["op_id"], spec.layer if spec is not None else None)
        if layer_idx is None and absorbed:
            for src in absorbed:
                src_spec = op_spec_by_key.get((int(occ.replica), src))
                layer_idx = extract_layer_index(src, src_spec.layer if src_spec is not None else None)
                if layer_idx is not None:
                    break
        layer_label = (
            f"Layer {layer_idx} [{arch.short_label}]"
            if not use_archetype_dedup and layer_idx is not None else arch.title
        )
        submodule = (
            _inherit_fused_submodule(
                absorbed, op_spec_by_key, struct_by_occ, lp, arch.scope,
                replica=int(occ.replica), stage=int(occ.stage),
            )
            if (spec is None and absorbed)
            else _resolve_op_submodule(rec, s_node, lp, arch.scope)
        )
        stream_idx = classify_stream_index(rec["stream"], rec["family"], rec["op_id"])
        die_obj = _resolve_die_for_occ(eff_case, occ)
        host_node_id = int(die_obj.node) if die_obj is not None else 0
        host_rc_id = str(die_obj.root_complex_id or "rc0") if die_obj is not None else ""
        if origin is None:
            sr_key = int(occ.stage), int(occ.replica)
            if sr_key not in peaks_by_sr:
                peaks_by_sr[sr_key] = _die_peaks_for_stage(eff_case, occ.stage, occ.replica)
            peaks = peaks_by_sr[sr_key]
            if occ.stage not in peaks_by_stage or occ.replica == 0:
                peaks_by_stage[occ.stage] = peaks
            start_ns = max(0, round(rec["start_us"] * NS_PER_US))
            end_ns = max(start_ns, round(rec["end_us"] * NS_PER_US))
            dur_us = max(0.0, rec["end_us"] - rec["start_us"])
            row_dur_ns = round(dur_us * NS_PER_US)
            if origin_row is not None and origin_row.evaluated_kernel.end_ns:
                start_ns, end_ns = origin_row.evaluated_kernel.start_ns, origin_row.evaluated_kernel.end_ns
                row_dur_ns = end_ns - start_ns
                dur_us = row_dur_ns / NS_PER_US
            (
                flops, matrix_flops, vec_ops, link_bytes, hbm_r, hbm_w, hbm_tot,
                mte2, mte3, fixpipe, l2_hit, h2d_bytes, d2h_bytes,
            ) = _resolve_replay_work_metrics(rec, spec)
            op_demand, cube_peak = _replay_resource_demands_ns(
                flops=flops, vector_ops=vec_ops, hbm_read=hbm_r, hbm_write=hbm_w,
                link_bytes=link_bytes, dtype=rec["dtype"], peaks=peaks, matrix_flops=matrix_flops,
                transport_bound_ms=rec["transport_bound_ms"], transport_obligations=rec["transport_obligations"],
                h2d_bytes=h2d_bytes, d2h_bytes=d2h_bytes,
            )
            row_l_star_ns = max(op_demand.values(), default=0)
            l_star_us = row_l_star_ns / NS_PER_US
            dom_bound, roof_eff = _classify_dominant_bound(op_demand, dur_us, link_bytes)
            roofline = Metric.unobserved() if roof_eff is None else Metric.present(roof_eff)
            gap_us = dur_us - l_star_us
            gap_ratio = Metric.present(dur_us / l_star_us) if l_star_us > 0 else Metric.unobserved()
            exposed_ns = row_dur_ns
            exposed_us = dur_us
            h2d_svc_bps = peaks["h2d_service_bps"]
            h2d_phys_bps = peaks["h2d_physical_ceiling_bps"]
            h2d_rate_source = peaks["h2d_source"]
            demands_ns.append(op_demand)
        else:
            if origin_row is None:
                raise ModelingError(f"origin_kernel_receipt_required:{occ}")
            evaluated = origin_row.evaluated_kernel
            physical = origin_row.physical_kernel
            issued = evaluated.issued_work.value_or(physical.declared_work)
            start_ns = evaluated.start_ns if evaluated.end_ns else round(evaluated.start_us * NS_PER_US)
            end_ns = evaluated.end_ns if evaluated.end_ns else round((evaluated.start_us + evaluated.duration_us) * NS_PER_US)
            row_dur_ns = end_ns - start_ns
            dur_us = row_dur_ns / NS_PER_US
            exposed_ns = evaluated.exposed_ns if evaluated.end_ns else round(evaluated.exposed_us * NS_PER_US)
            exposed_us = exposed_ns / NS_PER_US
            flops = evaluated.useful_flops
            vec_ops = evaluated.vector_ops
            link_bytes = float(evaluated.link_bytes)
            hbm_r, hbm_w, hbm_tot = evaluated.hbm_read_bytes, evaluated.hbm_write_bytes, evaluated.hbm_total_bytes
            mte2, mte3, fixpipe = issued.mte2_aic_bytes + issued.mte2_aiv_bytes, issued.mte3_bytes, issued.fixpipe_bytes
            l2_total = evaluated.l2_hit_bytes + (evaluated.l2_miss_bytes.value if evaluated.l2_miss_bytes.status == "present" else 0)
            l2_hit = evaluated.l2_hit_bytes / l2_total * _PERCENT if l2_total else 0.0
            h2d_bytes = float(evaluated.host_dma_bytes) if evaluated.fabric_tier == "host_h2d" else 0.0
            d2h_bytes = float(evaluated.host_dma_bytes) if evaluated.fabric_tier == "host_d2h" else 0.0
            l_star_us = evaluated.l_star_us
            row_l_star_ns = round(l_star_us * NS_PER_US)
            dom_bound = _ORIGIN_BOUND_LABELS[evaluated.bound_type]
            roofline = Metric.present(evaluated.roofline_efficiency)
            gap_us, gap_ratio = evaluated.gap_vs_l_star_us, evaluated.gap_ratio
            hw = origin.hardware_env
            cube_peak = _origin_cube_peak(hw, eff_case.model.compute_dtype, issued.aic_flops)
            host_channel = hw.fabric.value.tier("host_h2d") if hw.fabric.present else LookupResult.miss()
            h2d_svc_bps = host_channel.value.service_bw_gbps * BYTES_PER_GB if host_channel.found else None
            h2d_phys_bps = host_channel.value.physical_peak_gbps * BYTES_PER_GB if host_channel.found else 0.0
            h2d_rate_source = host_channel.value.bw_provenance if host_channel.found else ""
        desc = resolve_ascend_kernel_identity(
            rec["op_id"], spec, rec["family"], rec["recipe"], rec["shape"], rec["dtype"],
            eff_case, lp, sources_by_occ.get(occ, ()),
            struct_node=s_node, subgraph_info=sg_info,
            native_binding=_native_binding_from_pipeline(pipe) if spec is None else None,
            kernel_binding=rec.get("kernel_binding"),
        )
        sem_atoms = extract_semantic_atoms(
            rec["op_id"], rec["family"], rec["recipe"], absorbed, sharding=sharding,
        )
        comm_dom = resolve_comm_domain_tag(rec["op_id"], rec["family"], rec["recipe"], None, eff_case, sharding=sharding)
        if not comm_dom:
            reshard = rec.get("reshard_action")
            r_axis = str((reshard.axis if reshard is not None else "") or "").strip()
            r_kind = str((reshard.kind if reshard is not None else "") or "").strip()
            if not (r_axis and r_kind):
                t_obs = rec.get("transport_obligations")
                if isinstance(t_obs, Mapping):
                    r_axis = r_axis or str(t_obs.get("group_axis") or "").strip()
                    r_kind = r_kind or str(t_obs.get("collective") or t_obs.get("family") or "").strip()
            if r_axis and r_kind and r_kind != "none":
                comm_dom = f"{r_axis.upper()} ({r_kind})"
        op_binding, ascend_kernel, kernel_status, needs_new_kernel, new_kernel_spec, is_shipping_abi, opt_pillar = (
            _resolve_row_fusion_binding(rec, desc, pipe, spec, absorbed)
        )
        row_extras: _OperatorRowExtras = {
            "is_shipping_abi": is_shipping_abi,
            "dur_ns": row_dur_ns,
            "exposed_ns": exposed_ns,
            "l_star_ns": row_l_star_ns,
            "opt_pillar": opt_pillar,
            "kernel_binding": Slot.of(raw_kernel_binding) if (raw_kernel_binding := rec.get("kernel_binding")) is not None else EMPTY_SLOT,
            "precision_abi": Slot.of(raw_precision_abi) if (raw_precision_abi := rec.get("precision_abi")) is not None else EMPTY_SLOT,
            "op_spec": Slot.of(spec) if spec is not None else EMPTY_SLOT,
            "h2d_bytes": h2d_bytes,
            "d2h_bytes": d2h_bytes,
            "host_node_id": host_node_id,
            "host_root_complex_id": host_rc_id,
            "h2d_service_bw_gbps": Metric.present(float(h2d_svc_bps) / BYTES_PER_GB) if h2d_svc_bps else Metric.unobserved(),
            "h2d_physical_ceiling_gbps": Metric.present(h2d_phys_bps / BYTES_PER_GB) if h2d_phys_bps > 0.0 else Metric.unobserved(),
            "h2d_rate_source": h2d_rate_source,
        }
        if origin_row is not None:
            evaluated = origin_row.evaluated_kernel
            invocation = _slot_value(evaluated.abi_invocation)
            segment = _slot_value(evaluated.capture_segment_key)
            lineage = _slot_value(evaluated.capture_lineage)
            row_extras.update({
                "core_type": evaluated.core_type,
                "capture_mode": lineage.capture.effective_capture_mode if lineage else origin_row.physical_kernel.capture_mode,
                "capture_segment_id": segment.stable_id if segment else "",
                "abi_invocation": evaluated.abi_invocation,
                "abi_call_signature": invocation.render_call_signature() if invocation else "",
                "abi_signature_digest": invocation.signature_digest() if invocation else "",
                "microarch": Slot.of(_project_kernel_microarch(origin_row)),
                "pipeline_schedule": evaluated.pipeline_schedule,
                "host_submit_ns": evaluated.host_submit_ns,
                "descriptor_issue_ns": evaluated.descriptor_issue_ns,
                "mfu_pct": Metric.present(evaluated.mfu * _PERCENT),
                "vec_mfu_pct": Metric.present(evaluated.vec_mfu * _PERCENT),
                "mbu_pct": Metric.present(evaluated.mbu * _PERCENT),
                "read_mbu_pct": Metric.present(evaluated.read_mbu * _PERCENT),
                "write_mbu_pct": Metric.present(evaluated.write_mbu * _PERCENT),
                "link_util_pct": Metric.present(evaluated.link_util * _PERCENT),
                "host_dma_util_pct": Metric.present(evaluated.host_dma_util * _PERCENT),
                "subgraph_region": str(sg_info["subgraph_id"]) if sg_info is not None and "subgraph_id" in sg_info else "",
            })
            if evaluated.pipeline_schedule.present:
                schedule = evaluated.pipeline_schedule.value
                row_extras.update({
                    "sim_aic_mac_ratio": Metric.present(schedule.aic_mac_ratio),
                    "sim_aic_mte1_ratio": Metric.present(schedule.aic_mte1_ratio),
                    "sim_aic_mte2_active_ratio": Metric.present(schedule.aic_mte2_ratio),
                    "sim_aic_fixpipe_ratio": Metric.present(schedule.aic_fixpipe_ratio),
                    "sim_aic_scalar_ratio": Metric.present(schedule.aic_scalar_ratio),
                    "sim_aiv_vec_ratio": Metric.present(schedule.aiv_vec_ratio),
                    "sim_aiv_mte2_active_ratio": Metric.present(schedule.aiv_mte2_ratio),
                    "sim_aiv_mte3_ratio": Metric.present(schedule.aiv_mte3_ratio),
                    "flag_wait_ratio": Metric.present(schedule.flag_wait_ratio),
                    "cv_sync_wait_ratio": Metric.present(schedule.cv_sync_wait_ratio),
                })
        elif peaks is not None and op_demand is not None:
            # Replay rows carry evaluated work and timestamps even when they
            # have no leaf program or launch geometry.
            duration_s = dur_us / US_PER_SECOND
            vector_peak = peaks["vector_peak_ops_per_s"]
            read_s = hbm_r / peaks["hbm_read_bytes_per_s"] if hbm_r else 0.0
            write_s = hbm_w / peaks["hbm_write_bytes_per_s"] if hbm_w else 0.0
            bus_s = max(read_s, write_s) + peaks.get("hbm_rw_alpha", 0.0) * min(read_s, write_s)
            row_extras.update({
                "microarch": Slot.of(KernelMicroarchTelemetry(
                    split_k=0, db_depth=0, aic_aiv_path="",
                    gap_attribution_us=max(0.0, dur_us - l_star_us),
                    achieved_tflops=flops / (duration_s * _FLOPS_PER_TERAFLOP) if duration_s else 0.0,
                    achieved_bw_gbps=(link_bytes or hbm_tot) / (duration_s * BYTES_PER_GB) if duration_s else 0.0,
                    arithmetic_intensity=flops / hbm_tot if hbm_tot else 0.0,
                    roofline_ceiling_us=l_star_us,
                    l2_traffic_bytes=round(sum(
                        item.amount for item in rec["work"] if item.resource in {"l2_hit", "l2_miss"}
                    )),
                )),
                "mfu_pct": Metric.present(flops / (cube_peak * duration_s) * _PERCENT) if cube_peak and duration_s else Metric.not_applicable(),
                "vec_mfu_pct": Metric.present(vec_ops / (vector_peak * duration_s) * _PERCENT) if vector_peak and duration_s else Metric.not_applicable(),
                "mbu_pct": Metric.present(bus_s / duration_s * _PERCENT) if duration_s else Metric.not_applicable(),
                "read_mbu_pct": Metric.present(read_s / duration_s * _PERCENT) if duration_s else Metric.not_applicable(),
                "write_mbu_pct": Metric.present(write_s / duration_s * _PERCENT) if duration_s else Metric.not_applicable(),
                "link_util_pct": Metric.present(op_demand[CERT_FABRIC_RESOURCE_NAME] / row_dur_ns * _PERCENT) if row_dur_ns else Metric.not_applicable(),
            })
        row_fields: _OperatorRowFields = {
            "ordinal": len(prelim_rows),
            "occurrence": occ,
            "op_id": rec["op_id"],
            "layer": EMPTY_SLOT if layer_idx is None else Slot.of(layer_idx),
            "layer_label": layer_label,
            "submodule": submodule,
            "family": rec["family"],
            "recipe": rec["recipe"],
            "implementation": ascend_kernel,
            "stream": rec["stream"],
            "stream_index": stream_idx,
            "task_type": classify_task_type(rec["family"], flops, vec_ops, link_bytes),
            "shape": rec["shape"],
            "dtype": rec["dtype"],
            "predecessors": rec["predecessors"],
            "start_us": start_ns / NS_PER_US,
            "end_us": end_ns / NS_PER_US,
            "dur_us": dur_us,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "flops": flops,
            "vector_ops": vec_ops,
            "hbm_read_bytes": hbm_r,
            "hbm_write_bytes": hbm_w,
            "hbm_total_bytes": hbm_tot,
            "mte2_bytes": mte2,
            "mte3_bytes": mte3,
            "fixpipe_bytes": fixpipe,
            "link_bytes": link_bytes,
            "l2_hit_pct": l2_hit,
            "dominant_bound": dom_bound,
            "l_star_lean_us": l_star_us,
            "gap_us": gap_us,
            "gap_ratio": gap_ratio,
            "gap_radar_rank": 0,
            "roofline_efficiency": roofline,
            "absorbed_source_ops": absorbed,
            "archetype_id": arch.archetype_id,
            "archetype_title": layer_label,
            "model_scope": arch.scope,
            "repeat_count": 1,
            "logical_role": desc.logical_role,
            "ascend_kernel": ascend_kernel,
            "kernel_backend": desc.kernel_backend,
            "kernel_status": kernel_status,
            "source_ref": desc.source_ref,
            "tensor_contract": desc.tensor_contract,
            "exposed_dur_us": exposed_us,
            "cube_peak_flops_per_s": cube_peak,
            "bound_display": BOUND_DISPLAY_LABELS.get(dom_bound, dom_bound),
            "needs_new_kernel": needs_new_kernel,
            "new_kernel_spec": new_kernel_spec,
            "canonical_op_key": desc.canonical_op_key,
            "semantic_atoms": sem_atoms,
            "comm_domain_tag": comm_dom,
            "binding_state": op_binding,
        }
        if origin_row is not None:
            base_row: OperatorExportRow = OriginOperatorExportRow(
                **row_fields, **row_extras,
                capture_lineage=_slot_value(origin_row.evaluated_kernel.capture_lineage),
                physical_inputs=origin_row.physical_kernel.inputs,
                physical_outputs=origin_row.physical_kernel.outputs,
            )
        else:
            base_row = OperatorExportRow(**row_fields, **row_extras)
        prelim_rows.append(base_row)
    return prelim_rows, demands_ns, peaks_by_stage


def _resolve_deployment_mode(parsed: Case, phase: str) -> str:
    spine = _runtime_record(parsed, "single_spine")
    explicit = str(
        declared_field(parsed.runtime.metadata, "deployment_mode").value_or("")
        or spine.get("deployment_mode")
        or declared_field(parsed.runtime.metadata, "deployment_role").value_or("")
        or declared_field(parsed.runtime.metadata, "deployment").value_or("")
        or ""
    ).strip()
    if explicit:
        low = explicit.lower()
        return DEPLOYMENT_MODE_LABELS.get(low, explicit)
    mixed = str(parsed.runtime.mixed_mode or "none").strip().lower()
    p = parsed.runtime.parallel
    if mixed not in {"none", "off", ""}:
        return DEPLOYMENT_MODE_LABELS["colocated"]
    if p.pcp > 1 and p.cp > 1:
        return f"{DEPLOYMENT_MODE_LABELS['colocated']} (PCP+DCP)"
    prefix_mode = str(parsed.runtime.prefix_cache_mode or "private").strip().lower()
    if prefix_mode in {"shared", "pooled"} or bool(declared_field(parsed.runtime.metadata, "kv_pooled").value_or(False)):
        return DEPLOYMENT_MODE_LABELS["pd_pooled"]
    return DEPLOYMENT_MODE_LABELS["pd_unpooled"]


def _decode_view_acceptance(
    case: Case, step: StepRequest, active: Sequence[RequestView], output_tokens: int, proposals: int,
) -> tuple[int, float]:
    proposals = max((v.draft_proposal_tokens for v in active), default=0) or proposals
    if any(v.draft_advanced_tokens or v.draft_accepted_tokens for v in active):
        committed = sum(v.draft_advanced_tokens or (v.draft_accepted_tokens + int(v.samples)) for v in active)
        return proposals, committed / len(active)
    if not any(v.samples for v in active):
        return proposals, 0.0
    width, base = _resolve_speculative_tokens(
        case, output_budget=output_tokens, tokens_per_seq=step.tokens, emitted_tokens_per_seq=None,
        require_acceptance=True,
    )
    if base is None:
        raise ModelingError("origin_decode_acceptance_required")
    proposals = min(proposals, width - 1)
    expected = 0.0
    for view in active:
        if not view.samples:
            continue
        tokens = max(view.q_len, 1 + view.draft_proposal_tokens)
        if tokens == 1:
            expected += base if proposals > 0 else 1.0
            continue
        _, accepted = _resolve_speculative_tokens(
            case, output_budget=output_tokens, tokens_per_seq=tokens, emitted_tokens_per_seq=None,
            require_acceptance=True,
        )
        if accepted is None:
            raise ModelingError("origin_decode_acceptance_required")
        expected += accepted
    return proposals, expected / len(active)


class _Scenario(TypedDict):
    topology_preset: str
    deployment_mode: str
    prompt_tokens: int
    output_tokens: int
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    spec_method: str
    spec_proposals: int
    avg_accepted_tokens: float
    sequence_parallel: bool


def _extract_scenario_meta(
    parsed: Case, step_req: StepRequest, final_rows: Sequence[OperatorExportRow],
    *, speculative_method: str,
) -> _Scenario:
    topology_preset = str(declared_field(parsed.machine.topology_options, "topology_preset").value_or(""))
    reqs = parsed.workload.requests
    prompt_toks = int(reqs[0].prompt_tokens) if reqs else int(step_req.context or DEFAULT_SCENARIO_PROMPT_TOKENS)
    output_toks = int(reqs[0].output_tokens) if reqs else int(DEFAULT_SCENARIO_OUTPUT_TOKENS)
    spec_tokens = _count(declared_field(parsed.runtime.metadata, "draft_proposal_tokens").value_or(0), "draft_proposal_tokens")
    # Only a decode query width implies draft proposals; a prefill prompt width never does.
    inferred = max(0, int(step_req.tokens) - 1) if step_req.phase == "decode" else 0
    proposals = spec_tokens if spec_tokens > 0 else inferred
    if step_req.requests:
        active = tuple(v for v in step_req.requests if not v.padding)
        if not active:
            proposals, avg_accepted = 0, 0.0
        elif step_req.phase == "decode":
            proposals, avg_accepted = _decode_view_acceptance(parsed, step_req, active, output_toks, proposals)
        else:
            avg_accepted = sum(max(0, v.global_q_len or v.q_len) for v in active) / len(active)
    elif step_req.phase == "decode":
        q_width, accepted = _resolve_speculative_tokens(
            parsed, output_budget=output_toks, tokens_per_seq=step_req.tokens,
            emitted_tokens_per_seq=None, require_acceptance=True,
        )
        if accepted is None:
            raise ModelingError("origin_decode_acceptance_required")
        avg_accepted = accepted
        proposals = min(proposals, q_width - 1)
    else:
        avg_accepted = float(max(1, step_req.tokens))
    spec_method = _speculative_label(speculative_method) if proposals > 0 else "None"

    exec_pol = _runtime_record(parsed, "execution_policy")
    sp_enabled = bool(exec_pol.get("sp", False)) or any(
        "sp_gather" in r.op_id or "sp_shard" in r.op_id for r in final_rows
    )
    raw_tpot = _slot_value(parsed.slo.tpot_ms)
    tpot_slo = float(raw_tpot) if raw_tpot is not None else None
    raw_ttft = _slot_value(parsed.slo.ttft_ms)
    ttft_slo = float(raw_ttft) if raw_ttft is not None else None
    return {
        "topology_preset": topology_preset,
        "deployment_mode": _resolve_deployment_mode(parsed, step_req.phase),
        "prompt_tokens": prompt_toks,
        "output_tokens": output_toks,
        "tpot_slo_ms": tpot_slo,
        "ttft_slo_ms": ttft_slo,
        "spec_method": spec_method,
        "spec_proposals": proposals,
        "avg_accepted_tokens": avg_accepted,
        "sequence_parallel": sp_enabled,
    }


_cohort_counts: Callable[[int | Sequence[int], range], dict[int, int]] = _cohort_sequence_counts


def _normalize_bundle_sequences(
    sequences: int | Sequence[int], dp: int,
) -> tuple[int, int]:
    """Return ``(per_replica_peak_concurrency, cluster_concurrency)`` via ``cohort_sequence_counts``."""
    dp_n = max(1, int(dp))
    if isinstance(sequences, int):
        per_dp = max(1, int(sequences))
        return per_dp, max(1, per_dp * dp_n)
    counts = _cohort_counts(sequences, range(dp_n))
    return max(1, max(counts.values(), default=1)), max(1, sum(counts.values()))


def _occurrence_stage_label(occ: OpOccurrence) -> str:
    rank = occ.rank.value_or(-1)
    return f"r{int(occ.replica)}.p{int(occ.stage)}.d{rank}:{occ.op_id}"


def _build_stage_waterfall_entries(receipt: EngineStepReceipt) -> tuple[JsonObject, ...]:
    """Project canonical 4-stage ``EngineStepReceipt`` into exact int-ns telescoping entries."""
    entries: list[JsonObject] = []
    prev_span_ns: int | None = None
    for idx, stage in enumerate(receipt.stages):
        raw_span_ns = int(stage.span_ns)
        if idx == 0 or stage.status == "committed":
            eff_span_ns = raw_span_ns
        else:
            eff_span_ns = int(prev_span_ns) if prev_span_ns is not None else raw_span_ns
        delta_ns = 0 if prev_span_ns is None else int(prev_span_ns - eff_span_ns)
        prev_span_ns = eff_span_ns
        entries.append({
            "stage_id": stage.stage_id,
            "stack_track": stage.stack_track,
            "status": stage.status,
            "span_ns": eff_span_ns,
            "delta_ns": delta_ns,
            "span_ms": float(eff_span_ns) / float(NS_PER_MS),
            "delta_ms": float(delta_ns) / float(NS_PER_MS),
            "l_star_ns": int(stage.l_star_ns),
            "l_star_valid": bool(stage.l_star_valid),
            "idle_or_wait_ns": int(stage.idle_or_wait_ns),
            "plan_sha256": stage.plan_sha256,
            "execution_key_sha256": stage.execution_key_sha256,
            "rejection_reason": stage.rejection_reason,
        })
    return tuple(entries)


def _applied_pipeline_receipts(
    pipelines: Sequence[FusedPipelineDescriptor],
    *,
    applied_edits: Sequence[JsonObject] = (),
) -> tuple[JsonObject, ...]:
    """Project realized fusion evidence from a committed evaluation."""
    receipts = list(applied_edits)
    seen_outputs: set[str] = set()
    for pipe in pipelines:
        if len(pipe.absorbed_source_op_ids) < _MIN_FUSED_PIPELINE_MEMBERS:
            continue
        oid = str(pipe.owner.op_id)
        if oid in seen_outputs:
            continue
        seen_outputs.add(oid)
        receipts.append({
            "edit_id": oid,
            "opcode": "FuseRegion",
            "status": "applied",
            "verified": True,
            "output_occurrences": [oid],
            "members": list(map(str, pipe.absorbed_source_op_ids)),
        })
    return tuple(receipts)


def _apply_stage_exposed_ns(
    rows: Sequence[OperatorExportRow],
    archetypes: Sequence[LayerArchetypeSpec],
    stage: StageReceipt,
) -> tuple[list[OperatorExportRow], tuple[LayerArchetypeSpec, ...], int, int]:
    """Apply exact integer-ns exposure from a canonical ``StageReceipt`` onto unfolded rows."""
    occ_exp = {str(k): max(0, int(v)) for k, v in stage.exposed_ns_by_occ}
    has_receipt_occ = bool(occ_exp)
    spans_ns: dict[str, int] = defaultdict(int)
    out_rows: list[OperatorExportRow] = []
    total_exp_ns = 0
    for row in rows:
        lbl = _occurrence_stage_label(row.occurrence)
        s_ns = row.start_ns
        base_dur_ns = (
            int(row.dur_ns)
            if int(row.dur_ns) > 0
            else max(0, int(round(float(row.dur_us) * NS_PER_US)))
        )
        exp_ns = max(0, int(occ_exp.get(lbl, 0 if has_receipt_occ else row.exposed_ns)))
        if exp_ns > base_dur_ns and (row.dur_us <= 0.0 or exp_ns > base_dur_ns + 1):
            dur_ns = exp_ns
            dur_us = float(dur_ns) / NS_PER_US
            end_us = float(s_ns + dur_ns) / NS_PER_US
        else:
            dur_ns = base_dur_ns
            dur_us = row.dur_us
            end_us = row.end_us
        total_exp_ns += exp_ns
        fully_hidden = dur_ns > 0 and exp_ns == 0
        out_rows.append(replace(
            row,
            end_us=end_us,
            dur_us=dur_us,
            dur_ns=dur_ns,
            exposed_ns=exp_ns,
            exposed_dur_us=float(exp_ns) / NS_PER_US,
            is_overlapped=fully_hidden,
            gap_us=0.0 if fully_hidden else max(0.0, dur_us - row.l_star_lean_us),
            gap_ratio=(Metric.unobserved()) if fully_hidden else ((Metric.unobserved() if (raw_gap_ratio := dur_us / row.l_star_lean_us) is None else Metric.present(raw_gap_ratio)) if row.l_star_lean_us > 0.0 else (Metric.unobserved())),
        ))
        spans_ns[row.archetype_id] += exp_ns
    step_span_ns = max(total_exp_ns, int(stage.span_ns))
    idle_or_wait_ns = max(0, step_span_ns - total_exp_ns)
    updated_archs = tuple(
        replace(
            a,
            single_span_us=float(spans_ns[a.archetype_id]) / (NS_PER_US * float(max(1, a.repeat_count))),
        )
        for a in archetypes
    )
    return out_rows, updated_archs, step_span_ns, idle_or_wait_ns


def _select_final_receipt_stage(receipt: EngineStepReceipt) -> tuple[StageReceipt | None, StageReceipt, bool]:
    """Select the last committed waterfall stage and whether Stage 3 reverted to baseline."""
    def stage_for(stage_id: StageId) -> StageReceipt | None:
        stage = receipt.stage_for(stage_id)
        return stage.value if stage.found else None

    stage0 = stage_for("before_merged")
    stage1 = stage_for("stage1_ops_config")
    stage2 = stage_for("stage2_unmerged_pr")
    stage3 = stage_for("stage3_target_after")
    if stage3 is not None and stage3.status == "committed":
        final_stage = stage3
    elif stage2 is not None and stage2.status == "committed":
        final_stage = stage2
    elif stage1 is not None and stage1.status == "committed":
        final_stage = stage1
    elif stage0 is not None:
        final_stage = stage0
    else:
        final_stage = receipt.stages[-1]
    reverted = bool(
        stage3 is None
        or stage3.status != "committed"
        or (stage0 is not None and stage3.plan_sha256 == stage0.plan_sha256)
    )
    return stage0, final_stage, reverted


def _prepare_bundle_records(
    raw_records: Sequence[_RawRecord],
    *,
    archetypes: Sequence[LayerArchetypeSpec],
    use_archetype_dedup: bool,
) -> tuple[list[_RawRecord], frozenset[OpOccurrence]]:
    del archetypes, use_archetype_dedup
    topology = tuple(record["topology"] for record in raw_records)
    tail_closure = compute_acceptance_tail_closure(topology)
    kept = resolve_barrier_predecessors(
        topology, protected_occurrences=tail_closure, barrier_eps_us=OVERLAP_EXPOSED_EPS_US,
    )
    records_by_occurrence = {record["occurrence"]: record for record in raw_records}
    return [
        {**records_by_occurrence[row.occurrence], "predecessors": row.predecessors}
        for row in kept
    ], tail_closure


def _apply_display_dtypes(
    rows: Sequence[OperatorExportRow],
    *,
    eff_case: Case,
    archetypes: Sequence[LayerArchetypeSpec],
    rep_lp_by_idx: Mapping[int, LayerPlan],
    op_spec_by_occ: Mapping[OpOccurrence, OpSpec],
    op_spec_by_key: Mapping[tuple[int, str], OpSpec],
) -> list[OperatorExportRow]:
    """Surface precision ABI display tags (e.g. ``mxfp4``) after Engine & target synthesis."""
    arch_by_id = {a.archetype_id: a for a in archetypes}
    out: list[OperatorExportRow] = []
    for row in rows:
        arch = arch_by_id.get(row.archetype_id)
        lp = (
            rep_lp_by_idx.get(arch.rep_layer_index.value)
            if (arch is not None and arch.scope == "target" and arch.rep_layer_index.present)
            else None
        )
        spec = row.op_spec.value if row.op_spec.present else op_spec_by_occ.get(row.occurrence)
        disp_dt = resolve_operator_display_dtype(
            row.op_id, spec, row.family, row.recipe, row.dtype, eff_case, lp,
            absorbed_source_ops=row.absorbed_source_ops,
            op_spec_by_key=op_spec_by_key,
            replica=int(row.occurrence.replica),
        )
        out.append(replace(row, dtype=disp_dt) if disp_dt != row.dtype else row)
    return out


def _resolve_bundle_step_context(
    case: CaseInput,
    *,
    request: StepRequest | None,
    step_eval: StepEvaluation | None,
) -> tuple[Case, str, StepRequest, int, int, bool]:
    parsed = case if isinstance(case, Case) else parse_case(dict(case))
    spec_tokens = _count(declared_field(parsed.runtime.metadata, "draft_proposal_tokens").value_or(0), "draft_proposal_tokens")
    track_name = _resolve_case_stack_track(parsed)
    if step_eval is not None:
        if request is not None and request != step_eval.request:
            raise ModelingError("export_request_mismatch_step_eval")
        step_req = step_eval.request
    elif request is not None:
        step_req = request
    else:
        raise ModelingError(
            "missing_explicit_step_request: build_export_bundle requires explicit request or step_eval "
            "(silent decode StepRequest fabrication with 1024 context was deleted)."
        )
    dp_width = int(parsed.runtime.parallel.dp)
    if step_req.requests:
        active = sum(1 for view in step_req.requests if not view.padding)
        seq_count, cluster_conc = active, active * max(1, dp_width)
    else:
        seq_count, cluster_conc = _normalize_bundle_sequences(step_req.sequences, dp_width)
    has_view_draft_prepare = any(bool(v.draft_prepare) for v in (step_req.requests or ()))
    include_draft = (
        step_req.scope == "model" and spec_tokens > 0
        and (step_req.tokens > 1 or bool(step_req.draft_prepare) or has_view_draft_prepare)
        and parsed.model.auxiliary.present
    )
    return parsed, track_name, step_req, seq_count, cluster_conc, include_draft


def finalize_evaluation(
    case: CaseInput,
    *,
    request: StepRequest | None = None,
    step_eval: StepEvaluation | None = None,
    engine_step_receipt: EngineStepReceipt | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    observations_path: str | Path | None = None,
    weight_quant: str | None = None,
    cache_dtype: str | None = None,
    engram_host_offload: bool | None = None,
    include_vision_tower: bool | None = None,
    apply_preset_to_ignored: bool = False,
    target_envelope_applied: bool = False,
    rewrite_plan_sha256: str = "",
    rewrite_verification_passed: bool = False,
    applied_edit_receipts: tuple[JsonObject, ...] = (),
    reverted_to_native_baseline: bool = False,
    allow_unbound_formula: bool = True,
    top_k_radar: int = DEFAULT_GAP_RADAR_TOP_K,
    primitive_table: PrimitiveTableLike | None = None,
    handoff_tpot_ms: float | None = None,
    deployment_total_dies: int | None = None,
    pd_pool_summary: WireMap | None = None,
    serve_script_supplied: bool = False,
    co_design_opportunities: tuple[CoDesignOpportunity, ...] = (),
    va_serving_rules_summary: WireMap | None = None,
    struct_by_occ: _Structure | None = None,
    subgraph_by_occ: _Structure | None = None,
    fold_archetypes: bool = False,
    five_level_ladder: FiveLevelLadderMetrics | None = None,
) -> OriginReceipt:
    """[Cohesive-Pipeline] Finalize one evaluated step before report projection."""
    stage_waterfall: tuple[JsonObject, ...] = ()
    final_stage: StageReceipt | None = None
    eff_eval = step_eval
    eff_plan_digest = str(rewrite_plan_sha256 or "")
    eff_plan_verified = bool(rewrite_verification_passed)
    eff_reverted = bool(reverted_to_native_baseline)
    if engine_step_receipt is not None:
        _stage0, final_stage, receipt_reverted = _select_final_receipt_stage(engine_step_receipt)
        stage_waterfall = _build_stage_waterfall_entries(engine_step_receipt)
        eff_reverted = bool(eff_reverted or receipt_reverted)
        if eff_eval is None:
            eff_eval = _slot_value(final_stage.step_eval)
        if not eff_plan_digest:
            eff_plan_digest = str(final_stage.plan_sha256 or "")
        if not eff_plan_verified:
            eff_plan_verified = bool(final_stage.status == "committed" and final_stage.l_star_valid)
    if eff_eval is None:
        raise ModelingError(
            "export_bundle_requires_evaluated_receipt: "
            "pass step_eval/engine_step_receipt or call mindie_sim.reporting.build_export_bundle"
        )
    if not eff_eval.effective_case.present:
        raise ModelingError("step_evaluation_missing_effective_case")
    eff_dual_track = (
        dual_track_bounds
        if dual_track_bounds is not None
        else (_slot_value(engine_step_receipt.dual_track_bounds) if engine_step_receipt is not None else None)
    )
    if eff_dual_track is not None and not isinstance(eff_dual_track, DualTrackBoundSummary):
        raise ModelingError(f"export_bundle_dual_track_bounds_invalid:{type(eff_dual_track).__name__}")

    parsed, _track_name, step_req, seq_count, cluster_conc, include_draft = _resolve_bundle_step_context(
        case, request=request, step_eval=eff_eval,
    )
    eff_case = eff_eval.effective_case.value
    archetypes, full_schedule, rep_lp_by_idx, total_target_layers, total_draft_layers = (
        _discover_model_archetypes(eff_case, include_draft=include_draft)
    )
    origin: EvaluatedOriginReceipt | None
    physical_plan: PhysicalKernelPlan | None
    timeline: Sequence[OperatorSequenceRow]
    if isinstance(eff_eval, OriginStepEvaluation):
        origin = eff_eval.evaluated_origin
        physical_plan = eff_eval.physical_plan
        timeline = _sealed_origin_timeline(eff_eval)
    else:
        origin = physical_plan = None
        timeline = eff_eval.operators
    use_archetype_dedup = bool(
        origin is None and fold_archetypes and observations_path is None
        and (len(rep_lp_by_idx) < len(eff_case.model.layer_plans) or total_draft_layers > 1)
    )
    op_spec_by_occ = {
        row.occurrence: row.op_spec.value
        for row in eff_eval.operators
        if row.op_spec.present
    }
    op_spec_by_key: dict[tuple[int, str], OpSpec] = {
        (int(occ.replica), occ.op_id): spec
        for occ, spec in op_spec_by_occ.items()
    }
    sources_by_occ: dict[OpOccurrence, Sequence[SourceRef]] = {
        row.occurrence: row.sources
        for row in eff_eval.operators
        if row.sources
    }
    rebound_primitive_table = (
        primitive_table if primitive_table is not None else _slot_value(eff_eval.primitive_table)
    )
    raw_records = _timeline_to_raw_records(
        timeline, case=eff_case, op_spec_by_occ=op_spec_by_occ,
        step_transport_obligations=eff_eval.transport_obligations,
    )
    filtered_records, tail_closure = _prepare_bundle_records(
        raw_records, archetypes=archetypes, use_archetype_dedup=use_archetype_dedup,
    )
    prelim_rows, demands_ns, peaks_by_stage = _build_prelim_operator_rows(
        filtered_records, eff_case=eff_case, origin=origin, archetypes=archetypes, rep_lp_by_idx=rep_lp_by_idx,
        use_archetype_dedup=use_archetype_dedup, sources_by_occ=sources_by_occ,
        struct_by_occ=(struct_by_occ or {}), subgraph_by_occ=(subgraph_by_occ or {}),
        tail_closure=tail_closure,
        pipeline_by_occ=_pipeline_map_from_eval(eff_eval),
        op_spec_by_key=op_spec_by_key,
    )
    if origin is None:
        prelim_rows, archetypes, unfolded_span_ns, unfolded_idle_ns = _attribute_full_bundle_stream0(
            prelim_rows, archetypes,
        )
    else:
        prelim_rows, archetypes, unfolded_span_ns, unfolded_idle_ns = _project_origin_exposure(
            prelim_rows, archetypes, origin,
        )
    if origin is not None:
        summary = origin.summary
        step_l_star_ns = round(summary.l_star_step_us * NS_PER_US)
        step_cert_valid = step_l_star_ns <= unfolded_span_ns
        step_tight_res = tuple(
            name for name, bound in (
                ("resource_cut", summary.l_star_resource_cut_us),
                ("critical_path", summary.l_star_critical_path_us),
            )
            if step_l_star_ns > 0 and round(bound * NS_PER_US) == step_l_star_ns
        )
    elif final_stage is not None:
        prelim_rows, archetypes, unfolded_span_ns, unfolded_idle_ns = _apply_stage_exposed_ns(
            prelim_rows, archetypes, final_stage,
        )
        step_l_star_ns, step_cert_valid, step_tight_res = _project_replay_step_bounds(
            prelim_rows,
            demands_ns,
            step_eval=eff_eval,
            step_span_ns=unfolded_span_ns,
            evaluated_l_star_ns=int(final_stage.l_star_ns),
            evaluated_cert_valid=bool(final_stage.l_star_valid),
            case=eff_case,
            peaks_by_stage=peaks_by_stage,
        )
    else:
        full_span_ms = float(eff_eval.span_ms)
        if full_span_ms > 0.0:
            eval_span_ns = max(0, int(round(full_span_ms * NS_PER_MS)))
            if eval_span_ns > unfolded_span_ns:
                unfolded_idle_ns += eval_span_ns - unfolded_span_ns
                unfolded_span_ns = eval_span_ns
        step_l_star_ns, step_cert_valid, step_tight_res = _project_replay_step_bounds(
            prelim_rows,
            demands_ns,
            step_eval=eff_eval,
            step_span_ns=unfolded_span_ns,
            case=eff_case,
            peaks_by_stage=peaks_by_stage,
        )

    eff_edit_receipts = applied_edit_receipts
    if eff_plan_verified:
        eff_edit_receipts = _applied_pipeline_receipts(eff_eval.pipelines, applied_edits=eff_edit_receipts)

    if origin is None:
        prelim_rows = [
            replace(row, host_bubble_ns=row.exposed_ns)
            if row.core_type != "AICPU" and not row.is_overlapped and EXPOSED_BUCKET_MAP.get(
                _LEGACY_BOUND_RESOURCE.get(row.dominant_bound, ""),
            ) == "host_bubble" else row
            for row in prelim_rows
        ]

    # Capture per-layer timings strictly on unfolded rows BEFORE read-only display folding.
    unfolded_rows = tuple(prelim_rows)
    draft_steps = _collect_draft_proposal_steps(prelim_rows)
    per_layer_timings = _extract_per_layer_timings(prelim_rows, eff_case.model.layer_plans, demands_ns=demands_ns)
    if use_archetype_dedup:
        prelim_rows, demands_ns, archetypes = _aggregate_bundle_cohort_rows(
            prelim_rows, demands_ns, archetypes,
            layer_plans=eff_case.model.layer_plans,
            total_target_layers=total_target_layers,
        )

    prelim_rows = _apply_display_dtypes(
        prelim_rows, eff_case=eff_case, archetypes=archetypes,
        rep_lp_by_idx=rep_lp_by_idx, op_spec_by_occ=op_spec_by_occ,
        op_spec_by_key=op_spec_by_key,
    )
    if origin is None:
        prelim_rows, _ = _collapse_micro_split_ops(prelim_rows, demands_ns)
    archetypes, full_schedule = _reconcile_draft_schedule_repeats(
        archetypes, full_schedule, prelim_rows, draft_steps=draft_steps,
    )
    prelim_rows = _reorder_rows_by_archetype(prelim_rows, archetypes)
    final_rows, rank_order, reconcile_summary = _finalize_ranked_rows(prelim_rows, observations_path, origin, physical_plan)

    resident_memory = _slot_value(final_stage.memory_receipt) if final_stage is not None and _slot_value(final_stage.step_eval) is eff_eval else None
    bundle = _assemble_export_bundle(
        parsed=parsed, eff_case=eff_case, step_req=step_req, step_eval=eff_eval,
        seq_count=seq_count, cluster_conc=cluster_conc,
        graph_id=eff_eval.graph_id, pipelines=eff_eval.pipelines, final_rows=final_rows,
        rank_order=rank_order, reconcile_summary=reconcile_summary,
        archetypes=archetypes, full_schedule=full_schedule,
        total_target_layers=total_target_layers, total_draft_layers=total_draft_layers,
        use_archetype_dedup=use_archetype_dedup,
        target_envelope_applied=bool(target_envelope_applied or engine_step_receipt is not None),
        peaks_by_stage=peaks_by_stage, weight_quant=weight_quant, cache_dtype=cache_dtype,
        engram_host_offload=engram_host_offload, include_vision_tower=include_vision_tower,
        apply_preset_to_ignored=apply_preset_to_ignored, top_k_radar=top_k_radar,
        audit_triggers=(),
        rewrite_plan_sha256=eff_plan_digest, rewrite_verification_passed=eff_plan_verified,
        allow_unbound_formula=allow_unbound_formula,
        handoff_tpot_ms=handoff_tpot_ms,
        deployment_total_dies=deployment_total_dies,
        pd_pool_summary=pd_pool_summary,
        rebound_primitive_table=rebound_primitive_table,
        applied_edit_receipts=eff_edit_receipts,
        stream_core_budget_summary="",
        moe_route_summary={},
        serve_script_supplied=bool(serve_script_supplied),
        per_layer_timings=per_layer_timings,
        co_design_opportunities=tuple(co_design_opportunities),
        stage_waterfall=stage_waterfall,
        unfolded_step_span_ns=unfolded_span_ns,
        unfolded_idle_ns=unfolded_idle_ns,
        unfolded_l_star_ns=step_l_star_ns,
        unfolded_cert_valid=step_cert_valid,
        unfolded_tight_res=step_tight_res,
        engine_step_receipt=engine_step_receipt,
        dual_track_bounds=eff_dual_track,
        reverted_to_native_baseline=eff_reverted,
        va_serving_rules_summary=va_serving_rules_summary,
        resident_memory=resident_memory, origin=origin, five_level_ladder=five_level_ladder,
    )
    return OriginReceipt(
        EMPTY_SLOT if (raw_evaluation := _evaluation_receipt(bundle, unfolded_rows, eff_eval, eff_case, final_stage)) is None else Slot.of(raw_evaluation),
        bundle, Slot.of(resident_memory) if resident_memory is not None else EMPTY_SLOT, _occurrence_work(unfolded_rows, eff_eval),
    )


def _build_checkpoint_and_va_summary(
    parsed: Case,
    mem_ledger: MemoryCalculatorLedger,
    scen: _Scenario,
    seq_count: int,
    *,
    va_serving_rules_summary: WireMap | None = None,
) -> tuple[JsonObject | None, WireMap]:
    del mem_ledger, scen, seq_count
    hw_fam = normalize_hw_family(str(parsed.machine.sku or parsed.machine.name or resolve_arch_family_tag(parsed)))
    ckpt = _slot_value(resolve_default_checkpoint(str(parsed.model.name), hw_family=hw_fam))
    ckpt_summary: JsonObject | None = (
        {
            "repo_id": ckpt.repo_id,
            "quant_preset": ckpt.quant_preset,
            "kv_cache_dtype": ckpt.kv_cache_dtype,
            "uses_quarot": ckpt.uses_quarot,
            "modelers_url": ckpt.modelers_url,
        }
        if ckpt is not None else None
    )
    va_summary = dict(va_serving_rules_summary) if isinstance(va_serving_rules_summary, Mapping) else {}
    return ckpt_summary, va_summary


def _build_bundle_memory_and_sla(
    parsed: Case,
    *,
    step_req: StepRequest,
    seq_count: int,
    step_span_us: float,
    scen: _Scenario,
    weight_quant: str | None,
    cache_dtype: str | None,
    engram_host_offload: bool | None,
    include_vision_tower: bool | None,
    apply_preset_to_ignored: bool,
    handoff_tpot_ms: float | None,
    resident_memory: ResidentMemoryLedger | ResidentMemoryReceipt | None,
) -> tuple[MemoryCalculatorLedger, float, float, str, MacroWallTrigger | None]:
    """[Cohesive-Pipeline] Finalize the anchored capacity ledger and the matching role SLA."""
    declared_out = (
        max((int(req.output_tokens or 0) for req in parsed.workload.requests), default=0)
        if parsed.workload.requests else 0
    )
    if step_req.requests:
        geom_views = [v for v in step_req.requests if not v.padding] or list(step_req.requests)
        view_ctx = max((max(0, int(v.context or 0)) for v in geom_views), default=0)
        view_q = max((max(0, int(v.global_q_len or v.q_len)) for v in geom_views), default=0)
        view_seq = max(
            (max(0, int(v.context or 0)) + max(0, int(v.global_q_len or v.q_len)) for v in geom_views),
            default=0,
        )
        req_ctx = view_ctx if view_ctx > 0 else int(step_req.context)
        horizon_tokens = max(view_q, declared_out) if step_req.phase == "decode" else view_q
        ledger_seq_len = max(req_ctx + horizon_tokens, view_seq, 1)
    else:
        req_ctx = int(step_req.context)
        horizon_tokens = (
            max(int(step_req.tokens), declared_out)
            if step_req.phase == "decode" else int(step_req.tokens)
        )
        ledger_seq_len = max(req_ctx + horizon_tokens, int(step_req.tokens))
    ledger_conc = max(1, seq_count if seq_count > 0 else (len(step_req.requests) if step_req.requests else 1))
    asym_batch: Slot[tuple[int, ...]] = EMPTY_SLOT
    if not step_req.requests and not isinstance(step_req.sequences, int):
        dp_n = max(1, int(parsed.runtime.parallel.dp))
        counts = _cohort_counts(step_req.sequences, range(dp_n))
        cand_batch = tuple(int(counts[r]) for r in range(dp_n))
        if len(set(cand_batch)) > 1:
            asym_batch = Slot.of(cand_batch)
    if resident_memory is not None:
        mem_ledger = compute_memory_quant_ledger(
            parsed, phase=step_req.phase, seq_len=ledger_seq_len, concurrency=ledger_conc,
            memory_receipt=resident_memory, weight_quant=weight_quant, cache_dtype=cache_dtype,
            engram_host_offload=engram_host_offload, include_vision_tower=include_vision_tower,
            apply_preset_to_ignored=apply_preset_to_ignored,
        )
    elif step_req.requests or asym_batch.present:
        # Plain replay steps have no sealed ledger for explicit request geometry.
        hw_sku = str(parsed.machine.sku or parsed.machine.name)
        hw_family = normalize_hw_family(hw_sku or str(parsed.machine.arch_family))
        mem_case, _, _ = _resolve_case_overrides(
            parsed,
            hw_family=hw_family,
            weight_quant=weight_quant,
            cache_dtype=cache_dtype,
            engram_host_offload=engram_host_offload,
            include_vision_tower=include_vision_tower,
            apply_preset_to_ignored=apply_preset_to_ignored,
        )
        if step_req.requests:
            rectangular = str(step_req.layout or "").strip().upper() in RECTANGULAR_SEQUENCE_LAYOUTS
            view_extent = sum(
                int(v.physical_q_len if rectangular else v.logical_q_len)
                for v in step_req.requests
            )
            req_ws_tokens = max(1, int(step_req.padded_tokens or 0), view_extent)
            anchored_receipt = Memory(mem_case, workspace_tokens=req_ws_tokens).resident_memory_receipt(
                phase=step_req.phase,
                request_views=step_req.requests,
            )
        else:
            ws_tok = resolve_ledger_workspace_tokens(
                mem_case, phase=step_req.phase, resolved_seq=ledger_seq_len, resolved_conc=ledger_conc,
            )
            anchored_receipt = Memory(mem_case, workspace_tokens=ws_tok).resident_memory_receipt(
                phase=step_req.phase,
                sequence_tokens=ledger_seq_len,
                batch_per_dp=asym_batch.value,
            )
        mem_ledger = compute_memory_quant_ledger(
            mem_case,
            phase=step_req.phase,
            seq_len=ledger_seq_len,
            concurrency=ledger_conc,
            memory_receipt=anchored_receipt,
        )
        if apply_preset_to_ignored:
            mem_ledger = replace(mem_ledger, apply_preset_to_ignored=True)
    else:
        mem_ledger = compute_memory_quant_ledger(
            parsed, phase=step_req.phase,
            seq_len=ledger_seq_len,
            concurrency=ledger_conc, weight_quant=weight_quant,
            cache_dtype=cache_dtype, engram_host_offload=engram_host_offload,
            include_vision_tower=include_vision_tower,
            apply_preset_to_ignored=apply_preset_to_ignored,
        )
    eff_handoff = (
        max(0.0, _number(handoff_tpot_ms if handoff_tpot_ms is not None else declared_field(parsed.runtime.metadata, "handoff_tpot_ms").value_or(0.0), "handoff_tpot_ms"))
        if step_req.phase == "decode" else 0.0
    )
    avg_acc_val = float(scen["avg_accepted_tokens"])
    eff_tpot_ms = (
        (step_span_us / US_PER_MS / (avg_acc_val if avg_acc_val > 0.0 else 1.0)) + eff_handoff
        if step_req.phase == "decode" else (step_span_us / US_PER_MS)
    )
    raw_sla_target = scen["tpot_slo_ms"] if step_req.phase == "decode" else scen["ttft_slo_ms"]
    min_headroom = min((st.headroom_bytes for st in mem_ledger.stage_budgets), default=0.0)
    if raw_sla_target is None or float(raw_sla_target) <= 0.0:
        sla_regime = "HBM_CAPACITY_EXCEEDED" if not bool(mem_ledger.fits_hbm) else "UNCONSTRAINED"
        return mem_ledger, eff_handoff, 0.0, sla_regime, None
    macro_wall = evaluate_macro_wall_trigger(
        tpot_ms=eff_tpot_ms,
        tpot_slo_ms=float(raw_sla_target),
        hbm_used_bytes=float(mem_ledger.max_stage_hbm_bytes),
        hbm_usable_bytes=float(mem_ledger.usable_hbm_bytes),
        hbm_headroom_bytes=float(min_headroom),
    )
    sla_slack = float(macro_wall.sla_slack_ms)
    if not bool(mem_ledger.fits_hbm):
        sla_regime = "HBM_CAPACITY_EXCEEDED"
    elif sla_slack < 0.0:
        sla_regime = "SLA_VIOLATED"
    elif macro_wall.wall_kind == "HBM_CAPACITY_WALL":
        sla_regime = "HBM_CAPACITY_BOUND"
    else:
        sla_regime = "SLA_LATENCY_BOUND"
    return mem_ledger, eff_handoff, sla_slack, sla_regime, macro_wall


def _resolve_graph_capture_mode(parsed: Case) -> str:
    return str(parsed.runtime.graph_capture_mode or "none")


def _build_effective_config_dict(
    parsed: Case,
    mem_ledger: MemoryCalculatorLedger,
    scen: _Scenario,
    *,
    graph_capture_mode: str,
    track_name: str,
    stream_core_budget_summary: str,
    moe_route_summary: FrozenJsonObject,
    serve_script_supplied: bool,
) -> JsonObject:
    p = parsed.runtime.parallel
    return {
        "hardware_sku": str(parsed.machine.sku or parsed.machine.name),
        "arch_family": resolve_arch_family_tag(parsed),
        "has_mla": any(layer.attention == "mla" for layer in parsed.model.layer_plans),
        "tp": int(p.tp),
        "dp": int(p.dp),
        "ep": int(p.ep),
        "pp": int(p.pp),
        "dcp": int(p.cp),
        "pcp": int(p.pcp),
        "graph_capture_mode": graph_capture_mode,
        "feature_track": track_name,
        "feature_track_report": project_json(deepcopy(declared_field(parsed.runtime.metadata, "feature_track_report").value_or({}))),
        "weight_quant": str(mem_ledger.weight_quant or ""),
        "cache_dtype": str(mem_ledger.cache_dtype or ""),
        "spec_method": str(scen.get("spec_method", "None")),
        "spec_proposals": int(scen.get("spec_proposals", 0) or 0),
        "multistream_overlap_shared_expert": bool(
            moe_route_summary.get("multistream_overlap_shared_expert")
            if moe_route_summary
            else (
                declared_field(parsed.runtime.metadata, "multistream_overlap_shared_expert").value_or(False)
                or bool(parsed.runtime.multistream_overlap_shared_expert)
            )
        ),
        "enable_fused_mc2": _count(moe_route_summary.get("enable_fused_mc2") or 0, "enable_fused_mc2"),
        "moe_route": project_json(moe_route_summary),
        "stream_core_budget": stream_core_budget_summary,
        "serve_script_supplied": bool(serve_script_supplied),
    }


def _build_bundle_gap_radar(
    final_rows: Sequence[OperatorExportRow],
    rank_order: Sequence[int],
    *,
    step_span_us: float,
    top_k_radar: int,
) -> tuple[GapRadarRow, ...]:
    return tuple(
        GapRadarRow(
            rank=final_rows[idx].gap_radar_rank,
            layer_label=final_rows[idx].archetype_title or final_rows[idx].layer_label,
            submodule=final_rows[idx].submodule, op_id=final_rows[idx].op_id,
            family=final_rows[idx].family,
            implementation=final_rows[idx].ascend_kernel or final_rows[idx].implementation,
            dominant_bound=final_rows[idx].bound_display or final_rows[idx].dominant_bound,
            l_star_lean_us=final_rows[idx].l_star_lean_us * final_rows[idx].repeat_count,
            pred_us=final_rows[idx].exposed_dur_us * final_rows[idx].repeat_count,
            gap_us=final_rows[idx].gap_us * final_rows[idx].repeat_count,
            gap_ratio=final_rows[idx].gap_ratio,
            share_of_step_pct=(100.0 * final_rows[idx].exposed_dur_us * final_rows[idx].repeat_count / step_span_us if step_span_us > 0.0 else 0.0),
            repeat_count=final_rows[idx].repeat_count,
            logical_role=final_rows[idx].logical_role, kernel_status=final_rows[idx].kernel_status,
        )
        for idx in rank_order[: max(1, int(top_k_radar))]
    )


def _build_hw_peaks_and_die_summary(
    parsed: Case, p0: _StagePeaks,
) -> tuple[dict[str, float], str]:
    default_dt = str(p0.get("default_dtype") or "").strip()
    hw_peaks_summary = {
        "cube_peak_flops_per_s": _die_cube_peak_rate(p0["die"], default_dt, default_dt),
        "vector_peak_ops_per_s": float(p0["vector_peak_ops_per_s"]),
        "hbm_peak_bytes_per_s": float(p0["hbm_peak_bytes_per_s"]),
        "mte2_peak_bytes_per_s": float(p0.get("mte2_peak_bytes_per_s") or p0["hbm_peak_bytes_per_s"]),
        "mte3_peak_bytes_per_s": float(p0.get("mte3_peak_bytes_per_s") or p0["hbm_peak_bytes_per_s"]),
        "fixpipe_peak_bytes_per_s": float(p0["fixpipe_peak_bytes_per_s"]),
        "link_peak_bytes_per_s": float(p0["link_peak_bytes_per_s"]),
    }
    d0 = parsed.machine.dies[0]
    d_bufs = dict(d0.buffers)
    die_summary = (
        f"AIC={d0.aic_count}, AIV={int(d0.owner_count('vector') or 0)}, "
        f"L2={int(d_bufs.get('l2', 0)) // MIB_BYTES} MiB, "
        f"UB={int(d_bufs.get('ub', 0)) // KIB_BYTES} KiB, "
        f"HBM={hw_peaks_summary['hbm_peak_bytes_per_s'] / TB_BYTES:.2f} TB/s"
    )
    return hw_peaks_summary, die_summary


def _origin_hardware_summary(hardware: ResolvedHardwareEnv, dtype: str) -> tuple[dict[str, float], str]:
    hbm_rate = hardware.hbm_peak_gbps * BYTES_PER_GB
    arch = _slot_value(hardware.microarch)
    pipes = dict(arch.pipe_rates_per_s) if arch is not None else {}
    vectors = dict(hardware.vector_peaks_tflops)
    peaks = {
        "cube_peak_flops_per_s": _origin_cube_peak(hardware, dtype),
        "vector_peak_ops_per_s": (vectors["vector"] if "vector" in vectors else max(vectors.values(), default=0.0)) * _FLOPS_PER_TERAFLOP,
        "hbm_peak_bytes_per_s": hbm_rate,
        "mte2_peak_bytes_per_s": pipes.get("mte2_aic", hbm_rate),
        "mte3_peak_bytes_per_s": pipes.get("mte3", hbm_rate),
        "fixpipe_peak_bytes_per_s": pipes.get("fixpipe", 0.0),
        "link_peak_bytes_per_s": max((link.bw_gbps * link.rails for link in hardware.links), default=0.0) * BYTES_PER_GB,
    }
    if arch is None:
        return peaks, f"HBM={hbm_rate / TB_BYTES:.2f} TB/s"
    summary = (
        f"AIC={arch.aic_count}, AIV={arch.aiv_count}, L2={arch.l2_bytes // MIB_BYTES} MiB, "
        f"UB={arch.ub_bytes // KIB_BYTES} KiB, HBM={hbm_rate / TB_BYTES:.2f} TB/s"
    )
    return peaks, summary


def _resolve_calibrated_launch_us(
    parsed: Case, primitive_table: PrimitiveTableLike | None,
) -> tuple[float | None, float | None, float | None]:
    """Project each dispatch duration from its own declared or calibrated service."""
    def calibration_us(primitive: str, metric: str) -> float | None:
        if isinstance(primitive_table, PrimitiveTable):
            ns = _table_band_p50(primitive_table, primitive, metric)
            if ns.present:
                return ns.value / NS_PER_US
        return None

    submission = parsed.runtime.submission
    kernel_ms = submission.get("kernel_launch_ms")
    graph_ms = submission.get("graph_replay_ms")
    host = (_number(kernel_ms, "kernel_launch_ms") * US_PER_MS if kernel_ms is not None
            else calibration_us("P15_rts_stars", "host_submit_ns"))
    graph = (_number(graph_ms, "graph_replay_ms") * US_PER_MS if graph_ms is not None
             else calibration_us("P15_rts_stars", "npugraph_issue_ns"))
    return host, graph, calibration_us("P20_host_dma_sync", "pinned_dma_startup_ns")


def _canonical_step_request_digest_fields(step_req: StepRequest) -> dict[str, PlainJsonValue]:
    raw_seqs = step_req.sequences
    norm_seqs: PlainJsonValue = raw_seqs if isinstance(raw_seqs, int) else [int(v) for v in raw_seqs]
    norm_reqs: list[PlainJsonValue] = [
        [
            str(r.request_id), int(r.q_len), int(r.context), bool(r.samples), str(r.phase),
            int(r.prefix_tokens), int(r.priority), bool(r.padding), str(r.semantic_phase),
            str(r.execution_mode), bool(r.media_encoded), bool(r.draft_verify),
            bool(r.draft_prepare), int(r.draft_proposal_tokens),
            int(r.draft_accepted_tokens), int(r.draft_advanced_tokens), int(r.prompt_tokens),
        ]
        for r in (step_req.requests or ())
    ]
    return {
        "phase": str(step_req.phase),
        "scope": str(step_req.scope),
        "tokens": int(step_req.tokens),
        "context": int(step_req.context),
        "sequences": norm_seqs,
        "media_tokens_per_sequence": (
            step_req.media_tokens_per_sequence.value if step_req.media_tokens_per_sequence.present else None
        ),
        "draft_prepare": bool(step_req.draft_prepare),
        "requests": norm_reqs,
        "padded_tokens": int(step_req.padded_tokens),
        "layout": str(step_req.layout),
    }


def _compute_bundle_case_digest(
    parsed: Case,
    *,
    step_req: StepRequest,
    graph_id: str,
    track_name: str,
    weight_quant: str,
    cache_dtype: str,
    target_envelope_applied: bool,
    rewrite_plan_sha256: str,
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    handoff_tpot_ms: float = 0.0,
    deployment_mode: str = "",
    avg_accepted_tokens: float = 1.0,
    deployment_total_dies: int = 0,
    pd_pool_summary: WireMap | None = None,
) -> str:
    p = parsed.runtime.parallel
    payload = {
        "model": str(parsed.model.name),
        "sku": str(parsed.machine.sku or parsed.machine.name),
        **_canonical_step_request_digest_fields(step_req),
        "graph_id": str(graph_id),
        "track": str(track_name),
        "parallel": [int(p.dp), int(p.tp), int(p.ep), int(p.pp), int(p.cp), int(p.pcp)],
        "weight_quant": str(weight_quant),
        "cache_dtype": str(cache_dtype),
        "target_envelope": bool(target_envelope_applied),
        "plan_sha256": str(rewrite_plan_sha256),
        "tpot_slo_ms": (float(tpot_slo_ms) if tpot_slo_ms is not None else None),
        "ttft_slo_ms": (float(ttft_slo_ms) if ttft_slo_ms is not None else None),
        "handoff_tpot_ms": float(handoff_tpot_ms),
        "deployment_mode": str(deployment_mode),
        "avg_accepted_tokens": float(avg_accepted_tokens),
        "deployment_total_dies": int(deployment_total_dies),
        "pd_pool_summary": (
            {str(k): v for k, v in sorted(pd_pool_summary.items())}
            if isinstance(pd_pool_summary, Mapping) else None
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_bundle_step_accounting(
    final_rows: tuple[OperatorExportRow, ...],
    *,
    step_eval: StepEvaluation | None,
    unfolded_step_span_ns: int,
    unfolded_l_star_ns: int,
    unfolded_cert_valid: bool,
) -> tuple[int, int, float, float, int, float, bool]:
    sum_row_exposed_ns = sum(max(0, int(r.exposed_ns)) for r in final_rows)
    if unfolded_step_span_ns > 0:
        step_span_ns = max(int(unfolded_step_span_ns), sum_row_exposed_ns)
    elif step_eval is not None:
        step_span_ns = max(int(round(float(step_eval.span_ms) * NS_PER_MS)), sum_row_exposed_ns)
    else:
        min_start = min((r.start_us for r in final_rows), default=0.0)
        max_end = max((r.end_us for r in final_rows), default=0.0)
        step_span_ns = max(int(round(max(0.0, max_end - min_start) * NS_PER_US)), sum_row_exposed_ns)
    idle_or_wait_ns = max(0, step_span_ns - sum_row_exposed_ns)
    step_span_us = float(step_span_ns) / NS_PER_US
    op_sum_us = (
        float(sum(int(r.dur_ns) for r in final_rows)) / NS_PER_US
        if any(r.dur_ns > 0 for r in final_rows)
        else sum(r.dur_us * r.repeat_count for r in final_rows)
    )
    step_l_star_ns = max(0, int(unfolded_l_star_ns))
    step_l_star_us = float(step_l_star_ns) / NS_PER_US
    cert_valid = bool(unfolded_cert_valid and step_l_star_ns <= step_span_ns)
    return step_span_ns, idle_or_wait_ns, step_span_us, op_sum_us, step_l_star_ns, step_l_star_us, cert_valid



class _BundleExtras(TypedDict):
    applied_edit_receipts: tuple[JsonObject, ...]
    effective_config: JsonObject
    serve_script_supplied: bool
    per_layer_timings: Mapping[tuple[str, int], _LayerTiming]
    co_design_opportunities: tuple[CoDesignOpportunity, ...]
    stage_waterfall: tuple[JsonObject, ...]
    step_span_ns: int
    idle_or_wait_ns: int
    step_l_star_ns: int
    case_digest: str
    execution_key_sha256: str
    engine_step_receipt: Slot[EngineStepReceipt]
    reverted_to_native_baseline: bool
    host_launch_us: float | None
    graph_launch_us: float | None
    h2d_startup_us: float | None


class _ReplaceBundleEvidence(Protocol):
    def __call__(self, bundle: OriginExportBundle, /, **evidence: Unpack[_BundleExtras]) -> OriginExportBundle: ...


# The legacy bundle declaration describes JSON and numeric fields. Trace
# consumers still receive Python timing records and nullable dispatch timings.
_replace_bundle_evidence: _ReplaceBundleEvidence = replace


def _resolve_bundle_identity_and_extras(
    parsed: Case,
    *,
    step_req: StepRequest,
    graph_id: str,
    track_name: str,
    mem_ledger: MemoryCalculatorLedger,
    scen: _Scenario,
    graph_mode: str,
    stream_core_budget_summary: str,
    moe_route_summary: FrozenJsonObject,
    serve_script_supplied: bool,
    rebound_primitive_table: PrimitiveTableLike | None,
    origin: EvaluatedOriginReceipt | None,
    target_envelope_applied: bool,
    rewrite_plan_sha256: str,
    applied_edit_receipts: tuple[JsonObject, ...],
    per_layer_timings: Mapping[tuple[str, int], _LayerTiming],
    co_design_opportunities: tuple[CoDesignOpportunity, ...],
    stage_waterfall: tuple[JsonObject, ...],
    step_span_ns: int,
    idle_or_wait_ns: int,
    step_l_star_ns: int,
    engine_step_receipt: EngineStepReceipt | None,
    reverted_to_native_baseline: bool,
    handoff_tpot_ms: float = 0.0,
    deployment_total_dies: int = 0,
    pd_pool_summary: WireMap | None = None,
) -> _BundleExtras:
    eff_cfg = _build_effective_config_dict(
        parsed, mem_ledger, scen, graph_capture_mode=graph_mode, track_name=track_name,
        stream_core_budget_summary=stream_core_budget_summary,
        moe_route_summary=moe_route_summary if isinstance(moe_route_summary, Mapping) else {},
        serve_script_supplied=serve_script_supplied,
    )
    if origin is None:
        host_launch_us, graph_launch_us, h2d_startup_us = _resolve_calibrated_launch_us(parsed, rebound_primitive_table)
    else:
        hw = origin.hardware_env
        host = hw.primitive_band("P15_rts_stars", "host_submit_ns")
        graph = hw.primitive_band("P15_rts_stars", "npugraph_issue_ns")
        h2d = hw.primitive_band("P20_host_dma_sync", "pinned_dma_startup_ns")
        dispatch = hw.dispatch_envelope
        host_launch_us = (dispatch.value.host_submit_ms * US_PER_MS if dispatch.present and dispatch.value.host_submit_ms
                          else host.value / NS_PER_US if host.found else None)
        graph_launch_us = (dispatch.value.npugraph_issue_ms * US_PER_MS if dispatch.present and dispatch.value.npugraph_issue_ms
                           else graph.value / NS_PER_US if graph.found else None)
        h2d_startup_us = h2d.value / NS_PER_US if h2d.found else None
    case_digest = _compute_bundle_case_digest(
        parsed,
        step_req=step_req,
        graph_id=graph_id,
        track_name=track_name,
        weight_quant=str(mem_ledger.weight_quant or ""),
        cache_dtype=str(mem_ledger.cache_dtype or ""),
        target_envelope_applied=target_envelope_applied,
        rewrite_plan_sha256=rewrite_plan_sha256,
        tpot_slo_ms=scen.get("tpot_slo_ms"),
        ttft_slo_ms=scen.get("ttft_slo_ms"),
        handoff_tpot_ms=float(handoff_tpot_ms),
        deployment_mode=str(scen.get("deployment_mode") or ""),
        avg_accepted_tokens=float(scen.get("avg_accepted_tokens", 1.0)),
        deployment_total_dies=int(deployment_total_dies),
        pd_pool_summary=pd_pool_summary,
    )
    exec_key = ""
    if engine_step_receipt is not None:
        for st in reversed(engine_step_receipt.stages):
            if st.status == "committed" and st.execution_key_sha256:
                exec_key = str(st.execution_key_sha256)
                break
    if not exec_key:
        exec_key = hashlib.sha256(f"{case_digest}:{graph_id}:{step_span_ns}".encode()).hexdigest()
    return {
        "applied_edit_receipts": applied_edit_receipts,
        "effective_config": eff_cfg,
        "serve_script_supplied": bool(serve_script_supplied),
        "per_layer_timings": dict(per_layer_timings),
        "co_design_opportunities": tuple(co_design_opportunities),
        "stage_waterfall": tuple(stage_waterfall),
        "step_span_ns": step_span_ns,
        "idle_or_wait_ns": idle_or_wait_ns,
        "step_l_star_ns": step_l_star_ns,
        "case_digest": case_digest,
        "execution_key_sha256": exec_key,
        "engine_step_receipt": Slot.of(engine_step_receipt) if engine_step_receipt is not None else EMPTY_SLOT,
        "reverted_to_native_baseline": bool(reverted_to_native_baseline),
        "host_launch_us": host_launch_us,
        "graph_launch_us": graph_launch_us,
        "h2d_startup_us": h2d_startup_us,
    }


_EXPOSED_RESOURCES = tuple({resource: None for resource in EXPOSED_BUCKET_MAP.values()})
_LEGACY_BOUND_RESOURCE = MappingProxyType({
    "cube_bound": "cube", "vector_bound": "vector", "memory_bound": "hbm",
    "link_bound": "link", "host_h2d_bound": "h2d", "launch_bound": "launch",
})


def _model_hbm_service(
    traffic: ModelTrafficReceipt, origin: EvaluatedOriginReceipt | None, case: Case,
) -> tuple[float, float]:
    """Return bus service seconds and the effective ceiling for the same traffic mix."""
    if not traffic.ranks:
        return 0.0, 0.0
    if origin is None:
        placement = case.machine.validate_placement(case.runtime.parallel)
        read_rate = write_rate = sum(
            datapath_for_die(placement.die_for_rank(GlobalRank(rank))).require_hbm_read_bytes_per_s()
            for rank in traffic.ranks
        )
        alpha = 1.0
    else:
        hw = origin.hardware_env
        read_rate = write_rate = hw.hbm_peak_gbps * BYTES_PER_GB
        alpha = 1.0
        if hw.microarch.present:
            arch = hw.microarch.value
            read_rate = arch.hbm_read_gbps * BYTES_PER_GB
            write_rate = arch.hbm_write_gbps * BYTES_PER_GB
            alpha = arch.hbm_rw_alpha
            if hw.rate_overlay.present:
                overlay = hw.rate_overlay.value
                read, write, interleave = overlay.hbm_read_rate, overlay.hbm_write_rate, overlay.hbm_interleave_alpha
                read_rate = read.value if read.status == "present" else read_rate
                write_rate = write.value if write.status == "present" else write_rate
                alpha = interleave.value if interleave.status == "present" else alpha
        read_rate *= len(traffic.ranks)
        write_rate *= len(traffic.ranks)
    if read_rate <= 0 or write_rate <= 0:
        raise ModelingError("model_hbm_directional_rates_required")
    read_s = (traffic.active_weight_bytes + traffic.kv_read_bytes) / read_rate
    write_s = traffic.kv_write_bytes / write_rate
    bus_s = max(read_s + alpha * write_s, write_s + alpha * read_s)
    return bus_s, traffic.total_bytes / bus_s if bus_s else read_rate


def _seal_step_kpis(
    request: StepRequest, rows: Sequence[OperatorExportRow], *, origin: EvaluatedOriginReceipt | None,
    span_ns: int, l_star_ns: int, memory: MemoryCalculatorLedger, allocated: int,
    throughput: float | None, sequence_count: int, scenario: _Scenario, handoff_ms: float,
    legacy_utilization: tuple[float, float, float, float] | None, case: Case,
    origin_receipt_sha256: Slot[str] = EMPTY_SLOT,
) -> StepKpiReceipt:
    exposed = dict.fromkeys(_EXPOSED_RESOURCES, 0)
    summary = origin.summary if origin is not None else None
    if summary is not None:
        exposed.update(
            cube=round(summary.exposed_cube_us * NS_PER_US),
            vector=round(summary.exposed_vector_us * NS_PER_US),
            hbm=round(summary.exposed_hbm_us * NS_PER_US),
            comm=round(summary.exposed_comm_us * NS_PER_US),
            aicpu=round(summary.exposed_aicpu_us * NS_PER_US),
            host_bubble=round(summary.exposed_host_bubble_us * NS_PER_US),
        )
        used = summary.used_dies
        allocated = summary.allocated_dies or allocated
        throughput = summary.effective_tokens_per_step / (span_ns / NS_PER_SECOND) if span_ns else 0.0
        utilization = (summary.mfu * _PERCENT, summary.vec_mfu * _PERCENT,
                       summary.mbu * _PERCENT, summary.link_util * _PERCENT)
    else:
        if legacy_utilization is None:
            raise ModelingError("missing_legacy_step_utilization")
        utilization = legacy_utilization
        for row in rows:
            exposed["host_bubble"] += row.host_bubble_ns
            resource = "aicpu" if row.core_type == "AICPU" else _LEGACY_BOUND_RESOURCE.get(row.dominant_bound)
            if resource is not None:
                exposed[EXPOSED_BUCKET_MAP[resource]] += row.exposed_ns - row.host_bubble_ns
        observed_ranks = {_slot_value(row.occurrence.rank) for row in rows if _slot_value(row.occurrence.rank) is not None}
        used = min(allocated, max(len(observed_ranks), case.runtime.parallel.world_size)) if rows else 0
    idle = summary.idle_or_wait_ns if summary and summary.step_span_ns else span_ns - sum(exposed.values())
    span_ms = span_ns / NS_PER_MS
    decode, prefill = request.phase == "decode", request.phase == "prefill"
    tpot = None
    if decode:
        evaluated_tpot = summary.tpot_ms.value if summary is not None and summary.tpot_ms.status == "present" else None
        tpot = (evaluated_tpot if evaluated_tpot is not None else
                span_ms / (float(scenario["avg_accepted_tokens"]) or 1.0)) + handoff_ms
    ttft = (summary.ttft_ms.value if summary is not None and summary.ttft_ms.status == "present" else span_ms) if prefill else None
    metric: Literal["tpot_ms", "ttft_ms"] | None = "tpot_ms" if decode else ("ttft_ms" if prefill else None)
    target = scenario["tpot_slo_ms"] if decode else (scenario["ttft_slo_ms"] if prefill else None)
    observed = tpot if decode else ttft
    dimensions: tuple[SlaDimensionReceipt, ...] = ()
    verdict: Literal["UNCONSTRAINED", "UNRESOLVED", "FAIL"] = "UNCONSTRAINED"
    tail_status: Literal["not_applicable", "unresolved_tail"] = "not_applicable"
    margin = None
    if metric is not None and target is not None and target > 0 and observed is not None:
        margin = target - observed
        verdict = "FAIL" if margin < 0 else "UNRESOLVED"
        tail_status = "unresolved_tail"
        dimensions = (SlaDimensionReceipt(
            metric, 1.0, "evaluated_step", "device_commit", "step_latency", EMPTY_SLOT if target is None else Slot.of(target), Metric.unobserved() if observed is None else Metric.present(observed),
            verdict, 1, 1.0, Metric.unobserved(), tail_status,
            origin_receipt_sha256.value if origin_receipt_sha256.present else (origin.receipt_sha256 if origin else ""),
        ),)
    used_bytes = origin.memory.total_used_bytes if origin is not None else memory.max_stage_hbm_bytes
    usable_bytes = origin.memory.usable_hbm_budget_bytes if origin is not None else memory.usable_hbm_bytes
    installed_bytes = origin.memory.installed_hbm_bytes if origin is not None else memory.die_hbm_capacity_bytes
    placement = case.machine.validate_placement(case.runtime.parallel)
    traffic = seal_model_traffic(
        (int(row.occurrence.rank.value) if row.occurrence.rank.present
         else int(placement.stage_ranks(row.occurrence.replica, row.occurrence.stage)[0]),
         row.op_spec.value, row.repeat_count)
        for row in rows if row.op_spec.present
    )
    model_bus_s, traffic_peak = _model_hbm_service(traffic, origin, case)
    model_mbu = model_bus_s * NS_PER_SECOND * _PERCENT / span_ns if traffic_peak > 0 and span_ns > 0 else None
    per_allocated_die = per_used_die = None
    if throughput is not None:
        if allocated:
            per_allocated_die = throughput / allocated
        if used:
            per_used_die = throughput / used
    l_star_attainment = (
        (summary.overlap_efficiency if summary is not None else l_star_ns / span_ns) * _PERCENT
        if span_ns > 0 else None
    )
    return StepKpiReceipt(
        step_span_ns=span_ns, idle_or_wait_ns=idle, step_l_star_ns=l_star_ns,
        obs_wall=summary.obs_wall if summary is not None else EMPTY_SLOT,
        step_conservation_err_ns=summary.step_conservation_err_ns if summary else 0,
        waterfall_residual_ns=Metric.unobserved(), allocated_dies=allocated, used_dies=used,
        exposed_cube_ns=exposed["cube"], exposed_vector_ns=exposed["vector"], exposed_hbm_ns=exposed["hbm"],
        exposed_comm_ns=exposed["comm"], exposed_aicpu_ns=exposed["aicpu"], exposed_host_bubble_ns=exposed["host_bubble"],
        goodput_cluster_tps=Metric.unobserved() if throughput is None else Metric.present(throughput),
        active_weight_bytes=Metric.present(traffic.active_weight_bytes), kv_read_bytes=Metric.present(traffic.kv_read_bytes),
        kv_write_bytes=Metric.present(traffic.kv_write_bytes), model_mbu_pct=Metric.unobserved() if model_mbu is None else Metric.present(model_mbu),
        model_traffic_ranks=traffic.ranks, model_hbm_peak_bytes_per_s=Metric.present(traffic_peak) if traffic_peak > 0 else Metric.unobserved(),
        goodput_tps_per_allocated_die=Metric.unobserved() if per_allocated_die is None else Metric.present(per_allocated_die),
        goodput_tps_per_used_die=Metric.unobserved() if per_used_die is None else Metric.present(per_used_die),
        goodput_tps_per_node=(Metric.unobserved() if summary.goodput_tps_per_node is None else Metric.present(summary.goodput_tps_per_node)) if summary else (Metric.unobserved()),
        tpot_mean_ctx_ms=Metric.unobserved() if tpot is None else Metric.present(tpot), ttft_service_ms=Metric.unobserved() if ttft is None else Metric.present(ttft), step_latency_ms=Metric.unobserved() if span_ms is None else Metric.present(span_ms),
        unavailable_for_phase=(EMPTY_SLOT) if decode or prefill else (EMPTY_SLOT if request.phase is None else Slot.of(request.phase)),
        sla_metric=EMPTY_SLOT if metric is None else Slot.of(metric), sla_target_ms=EMPTY_SLOT if target is None else Slot.of(target), sla_dimensions=dimensions, sla_verdict=verdict,
        tail_status=tail_status, sla_margin_ms=Metric.unobserved() if margin is None else Metric.present(margin), sla_margin_pct=(Metric.unobserved() if (raw_sla_margin_pct := margin / target * _PERCENT) is None else Metric.present(raw_sla_margin_pct)) if margin is not None and target is not None else (Metric.unobserved()),
        step_budget_ms=(Metric.unobserved() if target is None else Metric.present(target)) if dimensions else (Metric.unobserved()), b_active_per_dp=Metric.unobserved() if sequence_count is None else Metric.present(sequence_count),
        b_vram_max=Metric.unobserved() if memory.max_hbm_concurrency_per_dp is None else Metric.present(memory.max_hbm_concurrency_per_dp),
        hbm_util_of_usable_pct=(Metric.unobserved() if (raw_hbm_util_of_usable_pct := used_bytes / usable_bytes * _PERCENT) is None else Metric.present(raw_hbm_util_of_usable_pct)) if usable_bytes else (Metric.unobserved()),
        hbm_util_of_capacity_pct=(Metric.unobserved() if (raw_hbm_util_of_capacity_pct := used_bytes / installed_bytes * _PERCENT) is None else Metric.present(raw_hbm_util_of_capacity_pct)) if installed_bytes else (Metric.unobserved()),
        l_star_attainment_pct=Metric.unobserved() if l_star_attainment is None else Metric.present(l_star_attainment),
        l_star_gap_ratio=(Metric.unobserved() if (raw_l_star_gap_ratio := span_ns / l_star_ns) is None else Metric.present(raw_l_star_gap_ratio)) if l_star_ns else (Metric.unobserved()),
        active_span_us=(Metric.unobserved() if summary.active_span_us is None else Metric.present(summary.active_span_us)) if summary else (Metric.unobserved()), bubble_ratio=(Metric.unobserved() if summary.bubble_ratio is None else Metric.present(summary.bubble_ratio)) if summary else (Metric.unobserved()),
        cube_mfu_pct=Metric.present(utilization[0]), vec_mfu_pct=Metric.present(utilization[1]),
        hbm_mbu_pct=Metric.present(utilization[2]), link_util_pct=Metric.present(utilization[3]),
        hbm_read_mbu_pct=Metric.present(summary.read_mbu * _PERCENT) if summary else Metric.unobserved(),
        hbm_write_mbu_pct=Metric.present(summary.write_mbu * _PERCENT) if summary else Metric.unobserved(),
    )


@runtime_checkable
class _LabeledStack(Protocol):
    @property
    def stack_label(self) -> str: ...


def _assemble_export_bundle(
    *, parsed: Case, eff_case: Case, step_req: StepRequest, step_eval: StepEvaluation | None,
    seq_count: int, cluster_conc: int, graph_id: str, pipelines: tuple[FusedPipelineDescriptor, ...],
    final_rows: tuple[OperatorExportRow, ...],
    rank_order: Sequence[int], reconcile_summary: ReconciliationSummary | None,
    archetypes: Sequence[LayerArchetypeSpec], full_schedule: Sequence[TraceScheduleEntry],
    total_target_layers: int, total_draft_layers: int, use_archetype_dedup: bool,
    target_envelope_applied: bool, peaks_by_stage: Mapping[int, _StagePeaks],
    weight_quant: str | None, cache_dtype: str | None, engram_host_offload: bool | None,
    include_vision_tower: bool | None, apply_preset_to_ignored: bool, top_k_radar: int,
    audit_triggers: tuple[JsonObject, ...] = (),
    rewrite_plan_sha256: str = "", rewrite_verification_passed: bool = False,
    allow_unbound_formula: bool = True,
    handoff_tpot_ms: float | None = None,
    deployment_total_dies: int | None = None,
    pd_pool_summary: WireMap | None = None,
    rebound_primitive_table: PrimitiveTableLike | None = None,
    applied_edit_receipts: tuple[JsonObject, ...] = (),
    stream_core_budget_summary: str = "",
    moe_route_summary: FrozenJsonObject,
    serve_script_supplied: bool = False,
    per_layer_timings: Mapping[tuple[str, int], _LayerTiming],
    co_design_opportunities: tuple[CoDesignOpportunity, ...] = (),
    stage_waterfall: tuple[JsonObject, ...] = (),
    unfolded_step_span_ns: int = 0,
    unfolded_idle_ns: int = 0,
    unfolded_l_star_ns: int = 0,
    unfolded_cert_valid: bool = True,
    unfolded_tight_res: tuple[str, ...] = (),
    engine_step_receipt: EngineStepReceipt | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    reverted_to_native_baseline: bool = False,
    va_serving_rules_summary: WireMap | None = None,
    resident_memory: ResidentMemoryReceipt | None = None,
    origin: EvaluatedOriginReceipt | None = None,
    five_level_ladder: FiveLevelLadderMetrics | None = None,
) -> ExportBundle:
    """[Cohesive-Pipeline] Materialize step accounting, scenario identity and historical report values."""
    del unfolded_idle_ns
    (
        step_span_ns, idle_or_wait_ns, step_span_us, op_sum_us,
        step_l_star_ns, step_l_star_us, cert_valid,
    ) = _resolve_bundle_step_accounting(
        final_rows, step_eval=step_eval, unfolded_step_span_ns=unfolded_step_span_ns,
        unfolded_l_star_ns=unfolded_l_star_ns, unfolded_cert_valid=unfolded_cert_valid,
    )
    summary = origin.summary if origin is not None else None
    if summary is not None:
        step_span_ns = summary.step_span_ns or round(summary.step_span_us * NS_PER_US)
        idle_or_wait_ns = summary.idle_or_wait_ns
        step_span_us = step_span_ns / NS_PER_US
        step_l_star_us = summary.l_star_step_us
        step_l_star_ns = round(step_l_star_us * NS_PER_US)
    tight_res = tuple(unfolded_tight_res)
    legacy_utilization = None
    if origin is None:
        p0 = peaks_by_stage.get(0) or _die_peaks_for_stage(eff_case, 0, 0)
        hw_peaks_summary, die_summary = _build_hw_peaks_and_die_summary(parsed, p0)
        cube_mfu, vec_mfu, hbm_mbu, link_util, net_roof = _compute_network_efficiency_summary(
            final_rows, step_span_us, p0, active_stage_count=max(1, len(peaks_by_stage)), peaks_by_stage=peaks_by_stage,
        )
        legacy_utilization = (cube_mfu, vec_mfu, hbm_mbu, link_util)
    else:
        hw_peaks_summary, die_summary = _origin_hardware_summary(origin.hardware_env, eff_case.model.compute_dtype)
        net_roof = origin.summary.overlap_efficiency * _PERCENT
    b_mix = _bottleneck_mix(final_rows)
    gap_radar = _build_bundle_gap_radar(
        final_rows, rank_order, step_span_us=step_span_us, top_k_radar=top_k_radar,
    )
    scen = _extract_scenario_meta(parsed, step_req, final_rows, speculative_method=_origin_speculative_method(eff_case))
    if origin is not None and not origin.memory.ledger.present:
        raise ModelingError("origin_resident_memory_ledger_required")
    mem_ledger, eff_handoff, sla_slack, sla_regime, macro_wall = _build_bundle_memory_and_sla(
        eff_case if origin is not None else parsed, step_req=step_req, seq_count=seq_count, step_span_us=step_span_us,
        scen=scen, weight_quant=weight_quant if origin is None else None, cache_dtype=cache_dtype if origin is None else None,
        engram_host_offload=engram_host_offload if origin is None else None,
        include_vision_tower=include_vision_tower if origin is None else None,
        apply_preset_to_ignored=apply_preset_to_ignored if origin is None else False, handoff_tpot_ms=handoff_tpot_ms,
        resident_memory=origin.memory.ledger.value if origin is not None else resident_memory,
    )
    eff_cluster_conc = max(0, int(cluster_conc))
    avg_tok = max(0.0, float(scen["avg_accepted_tokens"]))
    tps = (
        summary.goodput_cluster_tps if summary is not None else
        float(eff_cluster_conc) * avg_tok / max(step_span_us / US_PER_SECOND, MIN_POSITIVE_SECONDS)
    )
    num_dies = max(1, int(mem_ledger.total_dies or len(parsed.machine.dies)))
    n_tok_per_die = float(eff_cluster_conc) * avg_tok / float(num_dies)
    us_per_tok_die = (step_span_us / n_tok_per_die) if n_tok_per_die > MIN_DENOM_EPS else 0.0
    ckpt_summary, va_summary = _build_checkpoint_and_va_summary(
        parsed, mem_ledger, scen, max(1, seq_count),
        va_serving_rules_summary=va_serving_rules_summary,
    )
    track_name = _resolve_case_stack_track(parsed)
    active_ids = {r.archetype_id for r in final_rows}
    filtered_schedule = tuple(e for e in full_schedule if e.archetype_id in active_ids) if use_archetype_dedup else ()
    has_unbound = any(r.binding_state == BINDING_STATE_UNBOUND_FORMULA for r in final_rows)
    bundle_mode = MODE_MODELING if ((target_envelope_applied and allow_unbound_formula) or track_name == "target") else MODE_SIMULATION
    has_measured_match = reconcile_summary is not None and int(reconcile_summary.matched_sim_ops) > 0
    bundle_binding = (
        BINDING_STATE_UNBOUND_FORMULA if has_unbound
        else (BINDING_STATE_MEASURED if has_measured_match else BINDING_STATE_BOUND)
    )
    if pd_pool_summary is not None:
        eff_pd_pool: WireMap | None = dict(pd_pool_summary)
    else:
        raw_pd_pool = _slot_value(declared_field(parsed.runtime.metadata, "pd_pool_summary"))
        eff_pd_pool = raw_pd_pool if isinstance(raw_pd_pool, Mapping) else None
    if eff_pd_pool:
        scen["deployment_mode"] = DEPLOYMENT_MODE_LABELS["pd_disaggregated"]
    raw_dep_dies = (
        deployment_total_dies if deployment_total_dies is not None
        else (eff_pd_pool.get("used_dies") if eff_pd_pool else _slot_value(declared_field(parsed.runtime.metadata, "deployment_total_dies")))
    )
    eff_dep_dies = max(0, _count(raw_dep_dies or 0, "deployment_total_dies"))
    graph_mode = (origin.step_capture_summary.value.capture_mode if origin and origin.step_capture_summary.present
                  else _resolve_graph_capture_mode(parsed))
    bundle_extras = _resolve_bundle_identity_and_extras(
        parsed,
        step_req=step_req, graph_id=graph_id, track_name=track_name,
        mem_ledger=mem_ledger, scen=scen, graph_mode=graph_mode,
        stream_core_budget_summary=stream_core_budget_summary,
        moe_route_summary=moe_route_summary, serve_script_supplied=serve_script_supplied,
        rebound_primitive_table=rebound_primitive_table, origin=origin,
        target_envelope_applied=target_envelope_applied,
        rewrite_plan_sha256=rewrite_plan_sha256,
        applied_edit_receipts=applied_edit_receipts,
        per_layer_timings=per_layer_timings,
        co_design_opportunities=co_design_opportunities,
        stage_waterfall=stage_waterfall,
        step_span_ns=step_span_ns, idle_or_wait_ns=idle_or_wait_ns,
        step_l_star_ns=step_l_star_ns, engine_step_receipt=engine_step_receipt,
        reverted_to_native_baseline=reverted_to_native_baseline,
        handoff_tpot_ms=eff_handoff,
        deployment_total_dies=eff_dep_dies,
        pd_pool_summary=eff_pd_pool,
    )
    origin_sha = origin.receipt_sha256 if origin is not None else ""
    kpis = _seal_step_kpis(
        step_req, final_rows, origin=origin, span_ns=step_span_ns, l_star_ns=step_l_star_ns,
        memory=mem_ledger, allocated=eff_dep_dies or num_dies, throughput=tps,
        sequence_count=seq_count, scenario=scen, handoff_ms=eff_handoff,
        legacy_utilization=legacy_utilization, case=eff_case,
        origin_receipt_sha256=Slot.of(origin_sha),
    )
    bundle_extras["step_span_ns"] = kpis.step_span_ns
    bundle_extras["idle_or_wait_ns"] = kpis.idle_or_wait_ns
    bundle_extras["step_l_star_ns"] = kpis.step_l_star_ns
    representative = None
    if isinstance(step_eval, OriginStepEvaluation):
        first = next(iter(step_eval.evaluated_origin.kernels), None)
        representative = RepresentativeDetailRef(
            origin_sha if step_eval.evaluated_origin is origin else step_eval.evaluated_origin.receipt_sha256,
            step_eval.deployment_role, 0,
            first.occurrence_key[2] if first else 0, canonical_sha256(first.occurrence_key) if first else "",
        )
    if kpis.goodput_cluster_tps.status != "present":
        raise ModelingError("step_goodput_required")
    tps = kpis.goodput_cluster_tps.value
    cube_mfu, vec_mfu, hbm_mbu, link_util = (
        metric.value for metric in (kpis.cube_mfu_pct, kpis.vec_mfu_pct, kpis.hbm_mbu_pct, kpis.link_util_pct)
    )
    if summary is not None:
        per_die = kpis.goodput_tps_per_allocated_die
        if kpis.allocated_dies <= 0 or per_die.status != "present":
            raise ModelingError("step_allocated_die_goodput_required")
        tps_per_die = per_die.value
        exposed_us = {
            "cube": kpis.exposed_cube_ns / NS_PER_US,
            "vector": kpis.exposed_vector_ns / NS_PER_US,
            "hbm": kpis.exposed_hbm_ns / NS_PER_US,
            "comm": kpis.exposed_comm_ns / NS_PER_US,
            "aicpu": kpis.exposed_aicpu_ns / NS_PER_US,
            "host_bubble": kpis.exposed_host_bubble_ns / NS_PER_US,
        }
    else:
        tps_per_die = tps / num_dies
        exposed_us = {
            "memory": b_mix["memory_bound"]["duration_us"],
            "cube": b_mix["cube_bound"]["duration_us"],
            "vector": b_mix["vector_bound"]["duration_us"],
            "communication": b_mix["link_bound"]["duration_us"] + b_mix["host_h2d_bound"]["duration_us"],
        }
    stack_label = "Python / Host Runtime"
    if step_eval is not None and step_eval.stack_id:
        from mindie_agent.sim.compose.inputs import infer_workload_domain
        from mindie_agent.sim.schema.stack import STACK_HOOKS

        stack = STACK_HOOKS.get().resolve_adapter(Slot.of(step_eval.stack_id), workload_domain=infer_workload_domain(parsed.model))
        if isinstance(stack, _LabeledStack):
            stack_label = stack.stack_label
    bundle = OriginExportBundle(
        schema=EXPORT_BUNDLE_V3_SCHEMA, kpi_receipt=EMPTY_SLOT if kpis is None else Slot.of(kpis), five_level_ladder=EMPTY_SLOT if five_level_ladder is None else Slot.of(five_level_ladder),
        origin_receipt_sha256=origin_sha,
        evaluated_origins=(origin,) if origin is not None else (),
        replay_clocks=_origin_replay_clocks(step_eval) if isinstance(step_eval, OriginStepEvaluation) else None,
        subgraph_conservation=origin.subgraph_conservation if origin is not None else EMPTY_SLOT,
        winner_origin_sha256=origin_sha,
        resolved_deployment_sha256=origin.resolved_deployment_sha256 if origin else "",
        workload_binding_sha256=origin.workload_binding_sha256 if origin else "",
        stream_sync_edges=origin.stream_sync_edges if origin else (),
        layer_deltas=origin.layer_occurrence_deltas if origin else (),
        step_capture_summary=(EMPTY_SLOT if (raw_step_capture_summary := _slot_value(origin.step_capture_summary)) is None else Slot.of(raw_step_capture_summary)) if origin else (EMPTY_SLOT),
        feature_receipt=(EMPTY_SLOT if (raw_feature_receipt := _slot_value(origin.feature_receipt)) is None else Slot.of(raw_feature_receipt)) if origin else (EMPTY_SLOT),
        per_die_metrics=origin.summary.per_die if origin else (),
        non_kernel_ledger=(EMPTY_SLOT if (raw_non_kernel_ledger := _slot_value(origin.non_kernel_ledger)) is None else Slot.of(raw_non_kernel_ledger)) if origin else (EMPTY_SLOT),
        accuracy_verdict=(EMPTY_SLOT if (raw_accuracy_verdict := _slot_value(origin.accuracy_verdict)) is None else Slot.of(raw_accuracy_verdict)) if origin else (EMPTY_SLOT),
        resident_memory_ledger=_slot_value(origin.memory.ledger) if origin else None,
        representative_detail_ref=EMPTY_SLOT if representative is None else Slot.of(representative), stack_label=stack_label,
        model_name=str(parsed.model.name),
        hardware_sku=str(parsed.machine.sku or parsed.machine.name),
        phase=step_req.phase, scope=step_req.scope, graph_id=graph_id,
        tokens_per_seq=int(step_req.tokens), context_tokens=int(step_req.context), sequences=seq_count,
        step_span_us=step_span_us, operator_sum_us=op_sum_us,
        step_l_star_lean_us=step_l_star_us, step_certificate_valid=cert_valid,
        step_tight_resources=tight_res,
        throughput_tokens_per_s=tps, throughput_per_die_tokens_per_s=tps_per_die,
        network_cube_mfu=cube_mfu, network_vec_mfu=vec_mfu,
        network_mbu=hbm_mbu, network_link_util=link_util, network_roofline_efficiency=net_roof,
        exposed_breakdown_us=exposed_us, bottleneck_mix=b_mix, hardware_peaks=hw_peaks_summary,
        operators=final_rows, pipelines=pipelines, gap_radar=gap_radar,
        memory_ledger=mem_ledger, reconciliation=EMPTY_SLOT if reconcile_summary is None else Slot.of(reconcile_summary),
        archetypes=tuple(a for a in archetypes if a.archetype_id in active_ids),
        full_trace_schedule=filtered_schedule,
        total_target_layers=total_target_layers, total_draft_layers=total_draft_layers,
        graph_capture_mode=graph_mode,
        feature_track=track_name, hardware_die_summary=die_summary,
        target_envelope_applied=target_envelope_applied,
        n_tok_per_die=n_tok_per_die, us_per_tok_die=us_per_tok_die,
        sla_regime=sla_regime, sla_slack_ms=sla_slack,
        semantic_audit_triggers=audit_triggers,
        macro_wall_trigger=EMPTY_SLOT if macro_wall is None else Slot.of(macro_wall), rewrite_plan_sha256=rewrite_plan_sha256,
        rewrite_verification_passed=rewrite_verification_passed,
        recommended_checkpoint=EMPTY_SLOT if ckpt_summary is None else Slot.of(ckpt_summary), va_serving_rules_summary=Slot.of(_json_fields(va_summary)),
        analysis_mode=bundle_mode, binding_state=bundle_binding,
        has_unbound_formula_ops=has_unbound, handoff_tpot_ms=eff_handoff,
        cluster_concurrency=eff_cluster_conc, deployment_total_dies=eff_dep_dies,
        pd_pool_summary=EMPTY_SLOT if eff_pd_pool is None else Slot.of(_json_fields(eff_pd_pool)), calibration_basis=EMPTY_SLOT,
        dual_track_bounds=EMPTY_SLOT if dual_track_bounds is None else Slot.of(dual_track_bounds),
        topology_preset=scen["topology_preset"], deployment_mode=scen["deployment_mode"],
        prompt_tokens=scen["prompt_tokens"], output_tokens=scen["output_tokens"],
        tpot_slo_ms=Slot.of(tpot_target) if (tpot_target := scen["tpot_slo_ms"]) is not None else EMPTY_SLOT,
        ttft_slo_ms=Slot.of(ttft_target) if (ttft_target := scen["ttft_slo_ms"]) is not None else EMPTY_SLOT,
        spec_method=scen["spec_method"], spec_proposals=scen["spec_proposals"],
        avg_accepted_tokens=scen["avg_accepted_tokens"], sequence_parallel=scen["sequence_parallel"],
    )
    return _replace_bundle_evidence(bundle, **bundle_extras)
