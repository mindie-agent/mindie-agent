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
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from mindie_agent.contracts.digest import canonical_bytes
from mindie_agent.contracts.wire import read_bench_plan, write_bench_plan
from mindie_agent.sim.schema.bench_matrix import (
    BenchPlanV2,
    OperatorMatrixManifest,
    compute_plan_sha256,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import (
    ExportBundle,
    TraceProjection,
    matrix_hbm_bytes,
)
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, EngineeringAttributionRecord
from mindie_agent.sim.schema.step import EngineStepReceipt


def resolve_dual_track_bounds(
    *,
    five_level_report: Any = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    engine_step_receipt: EngineStepReceipt | None = None,
    t_obs_ns: int | None = None,
) -> DualTrackBoundSummary | None:
    """Resolve canonical L0 ``DualTrackBoundSummary`` without clamping or recomputation."""
    candidate: Any = dual_track_bounds
    if candidate is None and five_level_report is not None:
        candidate = getattr(five_level_report, "dual_track_bounds", None)
    if candidate is None and engine_step_receipt is not None:
        candidate = engine_step_receipt.dual_track_bounds
    if candidate is None:
        return None
    if not isinstance(candidate, DualTrackBoundSummary):
        raise ModelingError(f"reporting_dual_track_bounds_invalid:{type(candidate).__name__}")
    if t_obs_ns is not None and candidate.t_obs_ns != int(t_obs_ns):
        return replace(candidate, t_obs_ns=int(t_obs_ns))
    return candidate


def build_dual_track_bounds_payload(
    summary: DualTrackBoundSummary | None,
    *,
    t_obs_ns: int | None = None,
) -> dict[str, Any] | None:
    """Project L0 ``DualTrackBoundSummary`` into a read-only report payload preserving all 4 gaps."""
    if summary is None:
        return None
    if not isinstance(summary, DualTrackBoundSummary):
        raise ModelingError(f"reporting_dual_track_bounds_invalid:{type(summary).__name__}")
    eff = (
        replace(summary, t_obs_ns=int(t_obs_ns))
        if (t_obs_ns is not None and summary.t_obs_ns != int(t_obs_ns))
        else summary
    )
    attributions = tuple(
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
        "t_obs_ns": eff.t_obs_ns,
        "gap_global_ns": eff.gap_global_ns,
        "gap_cur_op_ns": eff.gap_cur_op_ns,
        "gap_witness_fused_ns": eff.gap_witness_fused_ns,
        "gap_sim_vs_obs_ns": eff.gap_sim_vs_obs_ns,
        "fusion_breakthrough_ns": eff.fusion_breakthrough_ns,
        "attributions": attributions,
    }


def build_five_level_report_payload(
    report: Any,
    *,
    t_obs_ns: int | None = None,
) -> dict[str, Any]:
    """Project ``FiveLevelReport.dual_track_bounds`` into a read-only report payload."""
    summary = resolve_dual_track_bounds(five_level_report=report, t_obs_ns=t_obs_ns)
    if summary is None:
        raise ModelingError("reporting_five_level_report_missing_dual_track_bounds")
    payload = build_dual_track_bounds_payload(summary)
    assert payload is not None
    return {
        "schema": str(getattr(report, "schema", "") or ""),
        "scenario_digest": str(getattr(report, "scenario_digest", "") or ""),
        "bound_scope": summary.bound_scope,
        "dual_track_bounds": payload,
    }


def _trace_chunks(events: Iterator[tuple[str, str]], counts: Counter[str]) -> Iterator[bytes]:
    yield b"[\n"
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
    yield b"\n]\n"


def prepare_trace(
    bundle: ExportBundle, *, include_pipe_lanes: bool = True,
    include_counters: bool = True, include_overlap: bool = True,
) -> TraceProjection:
    """Capture Insight events and counts at the reporting origin."""
    from mindie_agent.sim.export.trace_projection import (
        TRACE_EXPORT_RECEIPT_SCHEMA,
        TraceExportSummary,
        _iter_msprof_trace_json_lines,
    )

    counts: Counter[str] = Counter()
    chunks = tuple(_trace_chunks(_iter_msprof_trace_json_lines(
        bundle, encode=json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode,
        include_pipe_lanes=include_pipe_lanes, include_counters=include_counters,
        include_overlap=include_overlap,
    ), counts))
    return TraceProjection(chunks, TraceExportSummary(
        schema=TRACE_EXPORT_RECEIPT_SCHEMA, output_path="", model_name=bundle.model_name,
        hardware_sku=bundle.hardware_sku, phase=bundle.phase, graph_id=bundle.graph_id,
        total_events=counts.total(), metadata_events=counts["M"], complete_events=counts["X"],
        flow_pairs=counts["s"], counter_events=counts["C"],
        step_span_us=bundle.step_span_us, step_l_star_lean_us=bundle.step_l_star_lean_us,
        bytes_written=0, replayed_layers=len(bundle.full_trace_schedule) or len(bundle.archetypes),
    ))


def prepare_blind_plan(plan: BenchPlanV2, manifest: OperatorMatrixManifest) -> bytes:
    """Seal acquisition intent from the matrix origin's operator and fabric work."""
    rows = {}
    for row in manifest.rows:
        if row.sku == plan.sku:
            rows.setdefault(row.bench_case_id, row)
    document = plan.to_dict(include_seal=False)
    del document["reverse_index"], document["training_manifest_sha256"]
    for case in document["cases"]:
        del case["identities"]
        row = rows.get(case["case_id"])
        if row is not None:
            hbm_bytes = matrix_hbm_bytes(row)
            case["work_hbm_bytes"] = hbm_bytes
            case["work_link_payload_bytes"] = row.link_bytes
            case["work_bytes"] = row.link_bytes if case["kind"] == "collective" else hbm_bytes
        else:
            case["work_link_payload_bytes"] = case["work_bytes"]
    document["plan_sha256"] = compute_plan_sha256(document)
    return write_bench_plan(read_bench_plan(canonical_bytes(document), blind=True))
