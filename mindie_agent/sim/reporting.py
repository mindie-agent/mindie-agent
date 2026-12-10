# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only simulator bound reports."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Protocol, TypeAlias, runtime_checkable

from mindie_agent.contracts.digest import canonical_bytes
from mindie_agent.contracts.digest import canonical_sha256 as wire_sha256
from mindie_agent.contracts.wire import read_bench_plan, write_bench_plan
from mindie_agent.core.io import sha256_file_with_size
from mindie_agent.sim.export import publish_artifact_set as publish_artifact_set
from mindie_agent.sim.export.bundle import ExportBundle as SurfaceBundle
from mindie_agent.sim.export.public_view import project_public_scenario_config
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.reconciliation.ruler import require_reconciliation_runtime
from mindie_agent.sim.schema.bench_matrix import (
    BenchPlanV2,
    OperatorMatrixManifest,
    OperatorMatrixRow,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import TraceFormat, ns_to_us_exact
from mindie_agent.sim.schema.json_wire import (
    JsonValue,
    PlainJsonValue,
    plain_json_object,
    wire_array,
    wire_mapping,
)
from mindie_agent.sim.schema.report import (
    MAX_OBSERVATION_JSON_BYTES,
    ExportBundle,
    KernelObservationRow,
    TraceProjection,
    matrix_hbm_bytes,
)
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, EngineeringAttributionRecord
from mindie_agent.sim.schema.step import EngineStepReceipt


@dataclass(frozen=True, slots=True)
class ObservationCapture:
    path: Path
    sha256: str
    identity: Mapping[str, PlainJsonValue] | None


@dataclass(frozen=True, slots=True)
class ObservedKernelEvidence(KernelObservationRow):
    capture_sha256: str = ""
    source_row_index: int | None = None


def read_export_observation(path: str | Path) -> ObservationCapture:
    """Open a standalone CSV or a capture manifest that binds its digest and workload."""
    source = Path(path)
    if source.suffix.lower() != ".json":
        digest, _ = sha256_file_with_size(source)
        return ObservationCapture(source, digest, None)
    if source.stat().st_size > MAX_OBSERVATION_JSON_BYTES:
        raise ModelingError("export_observation_manifest_too_large")
    manifest: PlainJsonValue = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or manifest.get("schema") != "mindie-sim.export-observation/1":
        raise ModelingError("export_observation_manifest_schema_invalid")
    path_value, expected, identity = (manifest.get(key) for key in ("kernel_csv", "sha256", "identity"))
    if not isinstance(path_value, str) or not isinstance(identity, dict):
        raise ModelingError("export_observation_manifest_binding_required")
    csv_path = source.parent / path_value
    digest, _ = sha256_file_with_size(csv_path)
    if digest != expected:
        raise ModelingError("export_observation_digest_mismatch")
    return ObservationCapture(csv_path, digest, identity)


def export_observation_identity(bundle: SurfaceBundle) -> dict[str, PlainJsonValue]:
    config = project_public_scenario_config(bundle)
    return {
        "model": bundle.model_name, "case_sha256": bundle.case_digest, "hardware_sku": bundle.hardware_sku,
        "model_binding_sha256": bundle.model_binding_sha256, "checkpoint_sha256": bundle.checkpoint_sha256,
        "target_layers": bundle.total_target_layers, "draft_layers": bundle.total_draft_layers,
        "phase": bundle.phase, "scope": bundle.scope,
        "precision": config["weight_quant"], "kv_cache_dtype": config["kv_cache_dtype"],
        "indexer_kv_dtype": config["indexer_kv_dtype"],
        "speculative_method": config["speculative_method"], "speculative_proposals": bundle.spec_proposals,
        "parallel": {key: config[key] for key in ("dp", "tp", "ep", "pp", "pcp", "dcp", "local_tp", "shared_tp", "sp")},
        "prompt_tokens": bundle.prompt_tokens, "output_tokens": bundle.output_tokens,
        "context_tokens": bundle.context_tokens, "tokens_per_seq": bundle.tokens_per_seq,
        "concurrency_per_dp": bundle.sequences, "cluster_concurrency": bundle.cluster_concurrency,
        "workload_sha256": bundle.workload_binding_sha256, "capture_mode": bundle.graph_capture_mode,
    }


def bind_export_observation(bundle: SurfaceBundle, capture: ObservationCapture) -> SurfaceBundle:
    """Qualify one side's alignment and attach each source row's PMU and identity."""
    if not bundle.reconciliation.present:
        raise ModelingError("export_observation_alignment_required")
    reconciliation = bundle.reconciliation.value
    identity = export_observation_identity(bundle)
    mismatches = tuple(key for key in identity if capture.identity is not None
                       and canonical_bytes(capture.identity.get(key)) != canonical_bytes(identity[key]))
    status = "unidentified" if capture.identity is None else "incompatible" if mismatches else "compatible"
    source_rows = require_reconciliation_runtime().read_kernel_details(capture.path)
    digest, _ = sha256_file_with_size(capture.path)
    if digest != capture.sha256:
        raise ModelingError("export_observation_digest_mismatch")
    operators = []
    for op in bundle.operators:
        if not op.measured_kernels:
            operators.append(op)
            continue
        measurement, = op.measured_kernels
        source = source_rows[measurement.index]
        if (source.start_ns, source.duration_us, source.name, str(source.stream_id), str(source.task_id)) != (
            round(measurement.start_us * 1000), measurement.duration_us, measurement.name,
            measurement.stream_id, measurement.task_id,
        ):
            raise ModelingError(f"export_observation_row_identity_mismatch:{measurement.index}")
        pmu = {}
        if source.pmu is not None:
            for name, raw in source.pmu.counters:
                if raw.strip() in {"", "N/A", "NULL", "NaN", "nan"}:
                    continue
                value = float(raw)
                if not isfinite(value):
                    raise ModelingError(f"export_observation_nonfinite_pmu:{name}:{measurement.index}")
                pmu[name] = value
        operators.append(replace(
            op, obs_msprof_pmu=Metric.present(pmu) if pmu else Metric.unobserved(), pmu_source="observed_msprof" if pmu else op.pmu_source,
            binding_state=op.binding_state if status == "compatible" else "unqualified_observation",
            measured_kernels=(ObservedKernelEvidence(
                index=measurement.index, name=measurement.name, op_type=measurement.op_type,
                core=measurement.core, start_us=measurement.start_us, duration_us=measurement.duration_us,
                stream_id=measurement.stream_id, task_id=measurement.task_id,
                input_shapes=measurement.input_shapes, input_dtypes=measurement.input_dtypes,
                capture_sha256=digest, source_row_index=source.source_row_index,
            ),),
        ))
    matched = reconciliation.matched_kernels
    if status != "compatible":
        unmatched = sorted((*reconciliation.unmatched_kernels, *(
            row for op in bundle.operators for row in op.measured_kernels
        )), key=_kernel_index)
        reconciliation = replace(
            reconciliation, matched_sim_ops=0, matched_kernels=0, unmatched_kernels=tuple(unmatched),
            matched_sim_sum_us=0.0, matched_measured_sum_us=0.0,
            unmatched_measured_us=sum(row.duration_us for row in unmatched),
            median_ape_pct=Metric.unobserved(), p90_ape_pct=Metric.unobserved(),
            within_gate_count=0, within_gate_pct=Metric.unobserved(),
        )
    return replace(
        bundle, operators=tuple(operators), reconciliation=Slot.of(reconciliation),
        binding_state=bundle.binding_state if status == "compatible" else "unqualified_observation",
        calibration_basis=Slot.of({
            "status": status, "capture_sha256": digest, "mismatches": list(mismatches),
            "alignment": "one_to_one", "aligned_matches": matched,
            "qualified_matches": reconciliation.matched_kernels,
        }),
    )


def _kernel_index(row: KernelObservationRow) -> int:
    return row.index


@runtime_checkable
class _HasDualTrackBounds(Protocol):
    @property
    def dual_track_bounds(self) -> DualTrackBoundSummary | None: ...


@runtime_checkable
class _HasReportSchema(Protocol):
    @property
    def schema(self) -> str: ...


@runtime_checkable
class _HasScenarioDigest(Protocol):
    @property
    def scenario_digest(self) -> str: ...


@runtime_checkable
class _HasLadder(Protocol):
    @property
    def ladder(self) -> FiveLevelLadderMetrics | None: ...


_DualTrackPayload: TypeAlias = dict[str, PlainJsonValue | tuple[dict[str, PlainJsonValue], ...]]


def resolve_dual_track_bounds(
    *,
    five_level_report: _HasDualTrackBounds | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    engine_step_receipt: EngineStepReceipt | None = None,
    t_obs_ns: int | None = None,
) -> DualTrackBoundSummary | None:
    """Resolve canonical L0 ``DualTrackBoundSummary`` without clamping or recomputation."""
    candidate = dual_track_bounds
    if candidate is None:
        match five_level_report:
            case _HasDualTrackBounds(dual_track_bounds=bounds):
                candidate = bounds
    if candidate is None and engine_step_receipt is not None and engine_step_receipt.dual_track_bounds.present:
        candidate = engine_step_receipt.dual_track_bounds.value
    if candidate is None:
        return None
    if not isinstance(candidate, DualTrackBoundSummary):
        raise ModelingError(f"reporting_dual_track_bounds_invalid:{type(candidate).__name__}")
    if t_obs_ns is not None and (candidate.t_obs_ns.value if candidate.t_obs_ns.status == "present" else None) != int(t_obs_ns):
        return replace(candidate, t_obs_ns=Metric.present(int(t_obs_ns)))
    return candidate


def build_dual_track_bounds_payload(
    summary: DualTrackBoundSummary | None,
    *,
    t_obs_ns: int | None = None,
) -> _DualTrackPayload | None:
    """Project L0 ``DualTrackBoundSummary`` into a read-only report payload preserving all 4 gaps."""
    if summary is None:
        return None
    if not isinstance(summary, DualTrackBoundSummary):
        raise ModelingError(f"reporting_dual_track_bounds_invalid:{type(summary).__name__}")
    eff = (
        replace(summary, t_obs_ns=Metric.present(int(t_obs_ns)))
        if (t_obs_ns is not None and (summary.t_obs_ns.value if summary.t_obs_ns.status == "present" else None) != int(t_obs_ns))
        else summary
    )
    attributions: tuple[dict[str, PlainJsonValue], ...] = tuple(
        {
            "region_id": rec.region_id,
            "category": rec.category,
            "attributed_gain_ns": rec.attributed_gain_ns,
            "abi_query_key": rec.abi_query_key,
            "detail": rec.detail,
        }
        for rec in eff.attributions
        if isinstance(rec, EngineeringAttributionRecord)
    )
    return {
        "bound_scope": eff.bound_scope,
        "t_sim_ns": eff.t_sim_ns,
        "l_global_ns": eff.l_global_ns,
        "l_cur_ship_ns": eff.l_cur_ship_ns,
        "l_cur_fused_ns": eff.l_cur_fused_ns,
        "u_cur_ns": eff.u_cur_ns,
        "u_fused_ns": eff.u_fused_ns,
        "t_obs_ns": eff.t_obs_ns.value if eff.t_obs_ns.status == "present" else None,
        "gap_global_ns": eff.gap_global_ns,
        "gap_cur_op_ns": eff.gap_cur_op_ns,
        "gap_witness_fused_ns": eff.gap_witness_fused_ns,
        "gap_sim_vs_obs_ns": gap.value if (gap := eff.gap_sim_vs_obs_ns).status == "present" else None,
        "fusion_breakthrough_ns": eff.fusion_breakthrough_ns,
        "attributions": attributions,
    }


def build_five_level_report_payload(
    report: _HasDualTrackBounds,
    *,
    t_obs_ns: int | None = None,
) -> dict[str, PlainJsonValue | _DualTrackPayload]:
    """Project ``FiveLevelReport.dual_track_bounds`` into a read-only report payload."""
    summary = resolve_dual_track_bounds(five_level_report=report, t_obs_ns=t_obs_ns)
    if summary is None:
        raise ModelingError("reporting_five_level_report_missing_dual_track_bounds")
    payload = build_dual_track_bounds_payload(summary)
    assert payload is not None
    schema = ""
    scenario_digest = ""
    ladder: dict[str, PlainJsonValue] | None = None
    match report:
        case _HasReportSchema(schema=declared_schema):
            schema = str(declared_schema or "")
    match report:
        case _HasScenarioDigest(scenario_digest=declared_digest):
            scenario_digest = str(declared_digest or "")
    match report:
        case _HasLadder(ladder=metrics) if metrics is not None:
            ladder = asdict(metrics)
    return {
        "schema": schema,
        "scenario_digest": scenario_digest,
        "bound_scope": summary.bound_scope,
        "dual_track_bounds": payload,
        "five_level_ladder": ladder,
    }


def _trace_chunks(
    events: Iterator[tuple[str, str]], counts: Counter[str], trace_format: TraceFormat,
) -> Iterator[bytes]:
    yield b'{"traceEvents":[\n' if trace_format == "perfetto" else b"[\n"
    rows: list[str] = []
    first = True
    for phase, line in events:
        counts[phase] += 1
        rows.append(line)
        if len(rows) == 256:
            yield (("" if first else ",\n") + ",\n".join(rows)).encode()
            first = False
            rows.clear()
    if rows:
        yield (("" if first else ",\n") + ",\n".join(rows)).encode()
    yield b"\n]}\n" if trace_format == "perfetto" else b"\n]\n"


def prepare_msprof_trace(
    bundle: ExportBundle, *, include_pipe_lanes: bool = True,
    include_counters: bool = True, include_overlap: bool = True, trace_format: TraceFormat = "msprof",
) -> TraceProjection:
    """Serialize Insight events and the trace receipt from a sealed export bundle."""
    from mindie_agent.sim.export.public_view import require_step_kpis
    from mindie_agent.sim.export.trace_projection import (
        TRACE_EXPORT_RECEIPT_SCHEMA,
        TraceExportSummary,
        _iter_msprof_trace_json_lines,
    )
    from mindie_agent.sim.export.xlsx_summary import validate_export_bundle

    bundle = validate_export_bundle(bundle)
    kpis = require_step_kpis(bundle)
    counts: Counter[str] = Counter()
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if trace_format not in {"msprof", "perfetto"}:
        raise ValueError(f"invalid_trace_format:{trace_format}")
    encode_event: Callable[[Mapping[str, PlainJsonValue]], str] = encoder.encode
    lines = _iter_msprof_trace_json_lines(
        bundle, encode=encode_event, include_pipe_lanes=include_pipe_lanes,
        include_counters=include_counters, include_overlap=include_overlap,
    )
    chunks = tuple(_trace_chunks(lines, counts, trace_format))
    replayed_layers = {
        (entry.scope, entry.full_layer_index.value) for entry in bundle.full_trace_schedule
        if entry.full_layer_index.present
    } if bundle.full_trace_schedule else {
        (op.model_scope, op.layer.value) for op in bundle.operators if op.layer.present
    }
    return TraceProjection(chunks, TraceExportSummary(
        schema=TRACE_EXPORT_RECEIPT_SCHEMA, output_path="", model_name=bundle.model_name,
        hardware_sku=bundle.hardware_sku, phase=bundle.phase, graph_id=bundle.graph_id,
        total_events=counts.total(), metadata_events=counts["M"], complete_events=counts["X"],
        flow_pairs=counts["s"], counter_events=counts["C"],
        step_span_us=ns_to_us_exact(kpis.step_span_ns), step_l_star_lean_us=ns_to_us_exact(kpis.step_l_star_ns),
        bytes_written=0, replayed_layers=len(replayed_layers),
    ), ledger_sha256=str(bundle.effective_config["ledger_sha256"]))


prepare_trace = prepare_msprof_trace


def prepare_blind_plan(plan: BenchPlanV2, manifest: OperatorMatrixManifest) -> bytes:
    """Seal acquisition intent from the matrix origin's operator and fabric work."""
    rows: dict[str, OperatorMatrixRow] = {}
    for row in manifest.rows:
        if row.sku == plan.sku:
            rows.setdefault(row.bench_case_id, row)
    document = plan.to_dict(include_seal=False)
    del document["reverse_index"], document["training_manifest_sha256"]
    cases: list[JsonValue] = []
    for raw_case in wire_array(document["cases"], "bench_plan_cases_invalid"):
        case = wire_mapping(raw_case, "bench_plan_case_invalid")
        del case["identities"]
        matrix_row = rows.get(str(case["case_id"]))
        if matrix_row is not None:
            hbm_bytes = matrix_hbm_bytes(matrix_row)
            case["work_hbm_bytes"] = hbm_bytes
            case["work_link_payload_bytes"] = matrix_row.link_bytes
            case["work_bytes"] = matrix_row.link_bytes if case["kind"] == "collective" else hbm_bytes
        else:
            case["work_link_payload_bytes"] = case["work_bytes"]
        cases.append(case)
    document["cases"] = cases
    payload = plain_json_object(document)
    payload["plan_sha256"] = wire_sha256(payload)
    return write_bench_plan(read_bench_plan(canonical_bytes(payload), blind=True))
