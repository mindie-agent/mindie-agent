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
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindie_agent.contracts.ir.spine import (
    EvaluationReceipt,
    FractionMetric,
    Interval,
    LinkUtil,
    OpEvalMetrics,
    PhysicalBound,
)
from mindie_agent.sim.catalog.hardware_family import BYTES_PER_GB, resolve_sku_host_dma_rates
from mindie_agent.sim.catalog.npu_checkpoints import normalize_hw_family, resolve_default_checkpoint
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
from mindie_agent.sim.export.reconcile import (
    load_observation_bundle,
    reconcile_operators_with_kernels,
)
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.residency import resolve_ledger_workspace_tokens
from mindie_agent.sim.prediction.collectives.ports import (
    VALID_HOST_DIRECTIONS,
    RootComplexKey,
    host_transfer_demand,
)
from mindie_agent.sim.prediction.execution.layer_runs import discover_layer_cohorts
from mindie_agent.sim.prediction.execution.submission import SubmissionPolicy
from mindie_agent.sim.prediction.memory_accounting import (
    _resolve_case_overrides,
    compute_memory_quant_ledger,
)
from mindie_agent.sim.prediction.network.peaks import (
    _resolve_speculative_tokens,
    _unwrap_transport_receipt,
    extract_hardware_peaks,
    lookup_step_transport_obligation,
    occurrence_transport_bound_ms,
    step_transport_bound_ms,
)
from mindie_agent.sim.prediction.operator_analysis import cohort_sequence_counts
from mindie_agent.sim.prediction.operators.attention.common import RECTANGULAR_SEQUENCE_LAYOUTS
from mindie_agent.sim.prediction.program.recipes import HostStaging
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval,
    attribute_stream0_intervals,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    DEFAULT_SECTOR_BYTES,
    BoundAccess,
    DirectionalAccessRecord,
    SectorCoverage,
    _coverage_from_geometry,
    _record_coverage_at_sector,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import _table_band_p50
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.reporting import prepare_trace
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, ResidentMemoryReceipt
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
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
    EXPORT_BUNDLE_SCHEMA,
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
    ExportBundle,
    GapRadarRow,
    LayerArchetypeSpec,
    OccurrenceBound,
    OccurrenceWork,
    OperatorExportRow,
    OriginReceipt,
    ReconciledKernelGroup,
    ReconciliationSummary,
    TraceScheduleEntry,
    format_attnres_depth_note,
    op_dur_int_ns,
    op_exposed_int_ns,
    op_lstar_int_ns,
)
from mindie_agent.sim.schema.scenario import (
    DualTrackBoundSummary,
    evaluate_macro_wall_trigger,
)
from mindie_agent.sim.schema.step import (
    NS_PER_SECOND,
    CaseInput,
    EngineStepReceipt,
    FusedPipelineDescriptor,
    OperatorSequenceRow,
    OpOccurrence,
    StageReceipt,
    StepEvaluation,
    StepRequest,
    WorkItem,
    compute_acceptance_tail_closure,
    inward_floor_ns,
    resolve_arch_family_tag,
    resolve_barrier_predecessors,
)
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.contracts import (
    FusedRegionSummary,
    TensorRangeObligation,
    compose_step_obligations,
)

if TYPE_CHECKING:
    pass

_RECURRENT_MICRO_PATTERN = re.compile(r"^(.*)\.(recurrent_scan|chunk_kda)(\d+)$")
_RECOVER_SSM_MICRO_PATTERN = re.compile(r"^(?:(s\d+)\.)?l\d+\.(recover_ssm_commit\w*)$")
_RECOVER_SSM_KERNEL_NAME = "RecoverSSMStateCommit"
_RECOVER_SSM_ROLE_CLEAN_RE = re.compile(r"\s*\(×\d+\s*layers?\)\s*$")
_OP_ROW_FIELDS = frozenset(f.name for f in dataclass_fields(OperatorExportRow))
_BUNDLE_FIELDS = frozenset(f.name for f in dataclass_fields(ExportBundle))
_MIN_FUSED_PIPELINE_MEMBERS = 2
_REWRITE_FORMULA_PREFIX = "rewrite_formula:"


def prepare_origin_reports(receipt: OriginReceipt) -> OriginReceipt:
    """Seal the standard workbook, brief and Insight trace for a finalized step."""
    from mindie_agent.sim.export.xlsx_exporter import prepare_comparison_xlsx

    return replace(
        receipt,
        workbook=prepare_comparison_xlsx(receipt.bundle, artifact_names={}),
        trace=prepare_trace(receipt.bundle),
    )


def _occurrence_work(
    rows: Sequence[OperatorExportRow], step: StepEvaluation,
) -> tuple[OccurrenceWork, ...]:
    by_occurrence = {op.occurrence: op for op in step.operators}
    work = []
    for row in rows:
        execution = by_occurrence[row.occurrence]
        metadata = dict(row.op_spec.metadata) if row.op_spec is not None else {}
        wave = execution.wave
        work.append(OccurrenceWork(
            occurrence=row.occurrence, flops=row.flops, hbm_bytes=row.hbm_total_bytes,
            link_payload_bytes=row.link_bytes, work_bytes=metadata.get("work_bytes"),
            issued_cube_ops=metadata.get("issued_flops"), issued_vector_ops=metadata.get("issued_vector_ops"),
            t_compute_us=None,
            t_memory_us=wave.memory_ms * US_PER_MS if wave is not None else None,
            t_comm_us=wave.communication_ms * US_PER_MS if wave is not None else None,
            t_launch_us=None,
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
    transport: Mapping[str, Any] | None, window: Interval,
) -> tuple[LinkUtil, ...]:
    receipt = _unwrap_transport_receipt(transport)
    if receipt is None:
        return ()
    resources = receipt.get("resources") or {}
    links = []
    for link_id, resource in sorted(resources.items()):
        if resource.get("kind") != "pair":
            continue
        src, arrow, dst = link_id.rsplit(":", 1)[-1].partition(">")
        if not arrow or not (src.isdigit() and dst.isdigit()):
            continue
        wire_bytes = round(resource["wire_bytes"])
        capacity = resource["physical_capacity_bytes_per_ms"] * (window.end_ns - window.begin_ns) / NS_PER_MS
        links.append(LinkUtil(
            link_id=link_id, src=src, dst=dst, window=window, wire_bytes=wire_bytes,
            utilization=_utilization(wire_bytes, capacity, "byte", "missing_directed_link_supply"),
        ))
    return tuple(links)


def _occurrence_metrics(
    row: OperatorExportRow, graph_id: str, case: Case, supply_id: str,
    transport: Mapping[str, Any] | None,
) -> OpEvalMetrics:
    occ = row.occurrence
    die = _resolve_die_for_occ(case, occ)
    duration = row.dur_ns
    begin = round(row.start_us * NS_PER_US)
    hbm_r, hbm_w = round(row.hbm_read_bytes), round(row.hbm_write_bytes)
    owners = (str(die.rank),) if die is not None and occ.rank is not None else ()
    cube = row.cube_peak_flops_per_s * duration / NS_PER_SECOND if owners else None
    paths = datapath_for_die(die) if owners else None
    read_rate = paths.hbm_read_bytes_per_s if paths is not None else 0.0
    write_rate = paths.hbm_write_bytes_per_s if paths is not None else 0.0
    tr = hbm_r * NS_PER_SECOND / read_rate if read_rate > 0.0 else None
    tw = hbm_w * NS_PER_SECOND / write_rate if write_rate > 0.0 else None
    bus = max(tr, tw) + paths.hbm_rw_alpha * min(tr, tw) if tr is not None and tw is not None else None
    lower = (
        row.l_star_ns
        if owners and 0 < row.l_star_ns <= duration and not row.link_bytes
        and (not row.flops or cube) and not row.vector_ops
        and (not hbm_r or tr is not None) and (not hbm_w or tw is not None)
        else None
    )
    window = Interval(begin_ns=begin, end_ns=begin + duration)
    metadata = dict(row.op_spec.metadata) if row.op_spec is not None else {}
    useful_cube = float(metadata.get("useful_flops", row.flops))
    cube_capacity = cube if useful_cube == row.flops else None
    return OpEvalMetrics(
        occurrence_id=f"r{occ.replica}:s{occ.stage}:d{occ.rank}:{occ.op_id}",
        eligible_owners=owners, supply_id=supply_id, evidence_kind="engine_occurrence",
        window=window,
        duration_ns=duration, exposed_ns=row.exposed_ns,
        hidden_ns=duration - row.exposed_ns,
        useful_cube_ops=round(useful_cube), issued_cube_ops=round(metadata.get("issued_flops") or 0),
        useful_vector_ops=round(row.vector_ops), issued_vector_ops=round(metadata.get("issued_vector_ops") or 0),
        hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w,
        cube_mfu=_utilization(useful_cube, cube_capacity, "cube_flop", "missing_owner_or_cube_rate"),
        vector_util=_utilization(row.vector_ops, None, "vector_op", "missing_issued_vector_service"),
        read_mbu=_utilization(hbm_r, duration * read_rate / NS_PER_SECOND, "byte", "missing_read_supply"),
        write_mbu=_utilization(hbm_w, duration * write_rate / NS_PER_SECOND, "byte", "missing_write_supply"),
        total_mbu=_utilization(round(row.hbm_total_bytes), None, "byte", "missing_combined_supply"),
        two_row_mbu=_utilization(bus or 0.0, float(duration) if bus is not None else None, "ns", "missing_bus_supply"),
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
        op.occurrence: op.transport_obligations or lookup_step_transport_obligation(step.transport_obligations, op.occurrence)
        for op in step.operators
    }
    occurrences = tuple(_occurrence_metrics(
        row, step.graph_id, case, supply_id, transport.get(row.occurrence),
    ) for row in rows if row.dur_ns)
    step_duration = bundle.step_span_ns
    read = sum(row.hbm_read_bytes for row in occurrences)
    write = sum(row.hbm_write_bytes for row in occurrences)
    flops = sum(row.useful_cube_ops for row in occurrences)
    signed_lower = (
        final_stage.l_star_ns
        if final_stage is not None and final_stage.l_star_valid and final_stage.l_star_ns > 0
        and final_stage.step_eval is step and final_stage.span_ns == step_duration
        else None
    )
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
        cube_mfu=_utilization(flops, None, "cube_flop", "missing_eligible_owner_windows"),
        vector_util=_utilization(0, None, "vector_op", "missing_issued_vector_service"),
        read_mbu=_utilization(read, None, "byte", "missing_eligible_owner_windows"),
        write_mbu=_utilization(write, None, "byte", "missing_eligible_owner_windows"),
        total_mbu=_utilization(sum(round(row.hbm_total_bytes) for row in rows), None, "byte", "missing_combined_supply"),
        two_row_mbu=_utilization(0, None, "ns", "missing_eligible_owner_windows"),
        directed_link_util=(), logical_link_payload_bytes=sum(row.logical_link_payload_bytes for row in occurrences),
        cube_vector_overlap=(),
        overlap_ratio=_utilization(0, None, "eligible_die_window_ns", "missing_pipe_intervals"),
        bound=_physical_bound(step.graph_id, final_stage.bound_scope if signed_lower is not None else "current_op", step_duration, signed_lower),
    )
    return EvaluationReceipt(
        graph_sha256=step.graph_id, cohort_id=bundle.case_digest,
        occurrence_metrics=occurrences, layer_metrics=(),
        phase_metrics=(replace(step_metrics, occurrence_id=step.request.phase),),
        step_metrics=step_metrics, memory_peaks=(), service=None, bench_case_ids=(),
    )


def _filter_dataclass_kwargs(allowed: frozenset[str], extra: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in extra.items() if k in allowed}


def _resolve_case_stack_track(parsed: Case) -> str:
    """Project the resolved runtime stack track (including ``raw_eager=True``) onto canonical StackTrack."""
    meta = dict(parsed.runtime.metadata) if parsed.runtime.metadata else {}
    ep = meta.get("execution_policy") if isinstance(meta.get("execution_policy"), Mapping) else {}
    sp = meta.get("single_spine") if isinstance(meta.get("single_spine"), Mapping) else {}
    return str(
        sp.get("stack_track")
        or meta.get("feature_track")
        or ("eager" if (bool(meta.get("raw_eager")) or bool(ep.get("raw_eager"))) else "")
    ).strip()


def _format_layer_range(indices: Sequence[int]) -> str:
    if not indices:
        return ""
    ordered = sorted(set(int(x) for x in indices))
    if len(ordered) == 1:
        return f"L{ordered[0]}"
    if len(ordered) <= MAX_EXPLICIT_LAYER_LABELS:
        return ", ".join(f"L{x}" for x in ordered)
    diffs = {b - a for a, b in zip(ordered, ordered[1:], strict=False)}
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
        prefix = "Gated-MLA" if gated_mla else "MLA"
        attn_full = f"{prefix} + DSA (Lightning Indexer)" if indexer else prefix
        attn_short = f"{prefix}+DSA" if indexer else prefix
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


def _discover_model_archetypes(
    case: Case, *, include_draft: bool,
) -> tuple[
    tuple[LayerArchetypeSpec, ...],
    tuple[TraceScheduleEntry, ...],
    dict[int, Any],
    int,
    int,
]:
    cohort_plan = discover_layer_cohorts(case)
    archetypes: list[LayerArchetypeSpec] = [
        LayerArchetypeSpec(
            "target_embed", "target", "Target Embedding & Pre-Process (×1)", "Embed",
            1, (), "Pre", None,
        ),
    ]
    rep_lp_by_idx: dict[int, Any] = {}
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
            short_lbl, len(indices), indices, range_txt, cohort.representative_layer,
        ))
        for full_idx in indices:
            arch_id_by_full_layer[full_idx] = (arch_id, short_lbl)

    archetypes.append(LayerArchetypeSpec(
        "target_tail", "target", "Target Final Norm & LM Head / Spec Verify (×1)",
        "LMHead/Verify", 1, (), "Post", None,
    ))

    aux = case.model.auxiliary
    dspark = aux.dspark if aux is not None else None
    mtp_spec = aux.mtp if aux is not None else None
    draft_layers = 0
    draft_label = "DSpark" if dspark is not None else "MTP"
    if include_draft and (dspark is not None or mtp_spec is not None):
        d_spec = dspark or mtp_spec
        draft_layers = max(1, int(d_spec.layers or 1))
        d_desc = "MLA + Dense FFN" if str(d_spec.attention_kind).lower() == "mla" else "Draft Decoder"
        d_rng = f"L0..L{draft_layers - 1}" if draft_layers > 1 else "L0"
        d_idx_t = tuple(range(draft_layers))
        archetypes.extend([
            LayerArchetypeSpec("draft_pre", "draft", f"Draft [{draft_label}] — Context Feature Prep (×1)", f"Draft[{draft_label}]-Prep", 1, (), "Pre", None),
            LayerArchetypeSpec("draft_context_kv", "draft", f"Draft [{draft_label}] — Context KV Prolog (×{draft_layers})", f"Draft[{draft_label}]-CtxKV", draft_layers, d_idx_t, d_rng, 0),
            LayerArchetypeSpec("draft_arch_0", "draft", f"Draft [{draft_label}] — Parallel Block Draft Layer: {d_desc} (×{draft_layers})", f"Draft[{draft_label}]-Layer", draft_layers, d_idx_t, d_rng, 0),
            LayerArchetypeSpec("draft_tail", "draft", f"Draft [{draft_label}] — Final Norm, Logits & Markov Head (×1)", f"Draft[{draft_label}]-Head", 1, (), "Post", None),
        ])

    schedule: list[TraceScheduleEntry] = [
        TraceScheduleEntry("target_embed", "target", "Target Embedding & Pre-Process", None),
    ]
    for lp in case.model.layer_plans:
        a_id, short_lbl = arch_id_by_full_layer[int(lp.index)]
        schedule.append(TraceScheduleEntry(a_id, "target", f"Layer {lp.index} [{short_lbl}]", int(lp.index)))
    schedule.append(TraceScheduleEntry("target_tail", "target", "Target Final Norm & LM Head / Verify", None))
    if draft_layers > 0:
        schedule.append(TraceScheduleEntry("draft_pre", "draft", f"Draft [{draft_label}] Feature Prep", None))
        for d_idx in range(draft_layers):
            schedule.append(TraceScheduleEntry("draft_context_kv", "draft", f"Draft [{draft_label}] Context KV L{d_idx}", d_idx))
        for d_idx in range(draft_layers):
            schedule.append(TraceScheduleEntry("draft_arch_0", "draft", f"Draft [{draft_label}] Block Layer L{d_idx}", d_idx))
        schedule.append(TraceScheduleEntry("draft_tail", "draft", f"Draft [{draft_label}] Logits & Markov", None))

    return tuple(archetypes), tuple(schedule), rep_lp_by_idx, len(case.model.layer_plans), draft_layers


_HOST_RC_PIPE_PREFIX = "host_rc:"
_HOST_SOLO_H2D_PREFIX = "host_solo:h2d"
_HOST_SOLO_D2H_PREFIX = "host_solo:d2h"
_HBM_READ_WORK_KEYS = frozenset({"hbm:r", "hbm_r", "hbm:ctr_r", "hbm_read", "hbm_bus_r"})
_HBM_WRITE_WORK_KEYS = frozenset({"hbm:w", "hbm_w", "hbm:ctr_w", "hbm_write", "hbm_bus_w"})
_HOST_STAGING_RECIPE_TYPE = HostStaging


def _resolve_host_physical_rates(machine: Hardware) -> dict[str, Any]:
    """Resolve SKU physical die and root-complex host DMA ceilings separately from service rates."""
    host_rates = resolve_sku_host_dma_rates(machine)
    out = dict(host_rates)
    for direction in VALID_HOST_DIRECTIONS:
        phys_key = f"{direction}_physical_ceiling_bps"
        svc_key = f"{direction}_service_bps"
        rc_key = f"{direction}_rc_physical_ceiling_bps"
        rc_src = str(host_rates.get(f"{direction}_rc_physical_ceiling_source") or "")
        phys_cands = [
            float(v)
            for v in (host_rates.get(phys_key), host_rates.get(svc_key))
            if v is not None and float(v) > 0.0
        ]
        if machine is not None:
            solo = machine.host_solo_bw_gbps(direction)
            if solo is not None and float(solo) > 0.0:
                phys_cands.append(float(solo) * BYTES_PER_GB)
        out[phys_key] = max(phys_cands) if phys_cands else 0.0
        if rc_src == "explicit_transfer_channel_node_peak" and host_rates.get(rc_key):
            out[rc_key] = float(host_rates[rc_key])
        else:
            rc = float(host_rates.get(rc_key) or 0.0)
            rc_cands = [rc] if rc > 0.0 else []
            if machine is not None:
                rc_gbps = machine.host_root_complex_ceiling_gbps(direction)
                if rc_gbps is not None and float(rc_gbps) > 0.0:
                    rc_cands.append(float(rc_gbps) * BYTES_PER_GB)
            out[rc_key] = max(rc_cands) if rc_cands else 0.0
    return out


def _die_peaks_for_stage(case: Case, stage: int, replica: int = 0) -> dict[str, Any]:
    peaks = extract_hardware_peaks(case, stage=stage, replica=replica)
    die = peaks["die"]
    dpath = datapath_for_die(die)
    hbm_peak = float(peaks["hbm_peak_bytes_per_s"])
    hbm_read = float(dpath.hbm_read_bytes_per_s) if float(dpath.hbm_read_bytes_per_s) > 0.0 else hbm_peak
    hbm_write = float(dpath.hbm_write_bytes_per_s) if float(dpath.hbm_write_bytes_per_s) > 0.0 else hbm_peak
    host_rates = _resolve_host_physical_rates(case.machine)
    return {
        **peaks,
        "hbm_read_bytes_per_s": hbm_read,
        "hbm_write_bytes_per_s": hbm_write,
        "hbm_rw_alpha": float(dpath.hbm_rw_alpha),
        "h2d_physical_ceiling_bps": float(host_rates.get("h2d_physical_ceiling_bps") or 0.0),
        "d2h_physical_ceiling_bps": float(host_rates.get("d2h_physical_ceiling_bps") or 0.0),
        "h2d_rc_physical_ceiling_bps": float(host_rates.get("h2d_rc_physical_ceiling_bps") or 0.0),
        "d2h_rc_physical_ceiling_bps": float(host_rates.get("d2h_rc_physical_ceiling_bps") or 0.0),
        "h2d_service_bps": host_rates.get("h2d_service_bps"),
        "h2d_source": str(host_rates.get("h2d_source") or ""),
        "d2h_service_bps": host_rates.get("d2h_service_bps"),
        "d2h_source": str(host_rates.get("d2h_source") or ""),
        "machine": case.machine,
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


def _die_cube_peak_rate(die: Any, dtype: str, default_dtype: str = "") -> float:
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


def _op_lean_resource_demands_ns(
    *, flops: float, vector_ops: float, hbm_read: float, hbm_write: float,
    link_bytes: float, dtype: str, peaks: Mapping[str, Any],
    matrix_flops: Mapping[str, float] | Sequence[tuple[str, float]] = (),
    transport_bound_ms: float | None = None,
    transport_obligations: Mapping[str, Any] | None = None,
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

    def _demand_ns(work: float, rate: float) -> int:
        if work <= 0.0 or rate <= 0.0:
            return 0
        return inward_floor_ns(Fraction(work) * NS_PER_SECOND / Fraction(rate))

    valid_pairs = _normalize_matrix_flops(matrix_flops)
    if valid_pairs:
        cube_frac = Fraction(0)
        total_mf = 0.0
        cube_rate = 0.0
        for dt, mf in valid_pairs:
            rate = _die_cube_peak_rate(die, dt, default_dt)
            if rate > 0.0:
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
        cube_ns = _demand_ns(flops, cube_rate)
    else:
        cube_rate = _die_cube_peak_rate(die, default_dt, "") if default_dt else 0.0
        cube_ns = 0

    hbm_r_ns, hbm_w_ns = _coupled_hbm_demands_ns(hbm_read, hbm_write, hbm_r_rate, hbm_w_rate, alpha)
    if transport_bound_ms is not None:
        link_ns = inward_floor_ns(Fraction(max(0.0, float(transport_bound_ms))) * NS_PER_MS)
    elif transport_obligations is not None:
        resolved_tb = occurrence_transport_bound_ms(transport_obligations)
        link_ns = (
            inward_floor_ns(Fraction(max(0.0, float(resolved_tb[0]))) * NS_PER_MS)
            if resolved_tb is not None else 0
        )
    else:
        link_ns = _demand_ns(link_bytes, link_rate)
    return {
        "cube": cube_ns,
        "vector": _demand_ns(vector_ops, vec_rate),
        "hbm_read": hbm_r_ns,
        "hbm_write": hbm_w_ns,
        "h2d": _demand_ns(h2d_bytes, h2d_rate),
        "d2h": _demand_ns(d2h_bytes, d2h_rate),
        CERT_FABRIC_RESOURCE_NAME: link_ns,
    }, cube_rate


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
    return max(pairs, key=lambda item: item[1])[0], eff


def _directional_access_identity(
    record: DirectionalAccessRecord | Mapping[str, object] | None,
) -> tuple[str, int, str, int]:
    if isinstance(record, DirectionalAccessRecord):
        return record.direction, *record.identity
    if record is None:
        return "", 0, "", 0
    return (
        str(record.get("direction") or "").strip().lower(),
        int(record.get("die") or 0),
        str(record.get("allocation_id") or record.get("backing_allocation") or ""),
        int(record.get("tensor_version") or 0),
    )


def _extract_spec_directional_hbm(
    spec: OpSpec | None,
) -> tuple[tuple[TensorRangeObligation, ...], tuple[TensorRangeObligation, ...], tuple[Any, ...]]:
    """Extract directional HBM interval obligations and access records from ``OpSpec.metadata``."""
    if spec is None or not spec.metadata:
        return (), (), ()
    meta = dict(spec.metadata)
    read_obs = tuple(
        ob for ob in (meta.get("read_obligations") or ())
        if isinstance(ob, TensorRangeObligation)
    )
    write_obs = tuple(
        ob for ob in (meta.get("write_obligations") or ())
        if isinstance(ob, TensorRangeObligation)
    )
    records: list[Any] = []
    for key in ("directional_hbm_accesses", "directional_access_records", "bound_accesses"):
        raw = meta.get(key)
        if raw is None:
            continue
        items = (raw,) if isinstance(raw, Mapping) else tuple(raw)
        for item in items:
            rec = item.access_record if isinstance(item, BoundAccess) else item
            direction, _, _, _ = _directional_access_identity(rec)
            if direction in {"read", "write"}:
                records.append(rec)
    return read_obs, write_obs, tuple(records)


def _union_directional_hbm_by_die(
    read_obs: Sequence[TensorRangeObligation],
    write_obs: Sequence[TensorRangeObligation],
    access_records: Sequence[Any],
    *,
    sector_bytes: int = DEFAULT_SECTOR_BYTES,
    compose_visibility: bool = False,
) -> dict[int, tuple[int, int]]:
    """Exact per-die directional sector-interval union (``2x same 128B = 128B`` vs ``2x disjoint = 256B``)."""
    eff_reads: Sequence[TensorRangeObligation] = read_obs
    eff_writes: Sequence[TensorRangeObligation] = write_obs
    if compose_visibility and (read_obs or write_obs):
        summary = FusedRegionSummary(
            tier="K1", region_id="export_step_hbm", op_ids=(), semantic_work=(),
            issued_cube_flops_by_dtype=(), vector_ops_by_pipe=(),
            read_obligations=tuple(read_obs), write_obligations=tuple(write_obs),
            logical_transfer_bytes=0, issued_copy_bytes=0, dram_sector_bytes=0,
            turnaround_service_bytes=Fraction(), realized_l2_hit_bytes=0,
            comm_wire_bytes_by_link=(), stars_launch_count=0,
            aicpu_metadata_ms=Fraction(), sram_peaks_bytes=(), spec=None,
        )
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

    for raw_rec in access_records:
        rec = raw_rec.access_record if isinstance(raw_rec, BoundAccess) else raw_rec
        direction, die, alloc, ver = _directional_access_identity(rec)
        if direction not in {"read", "write"}:
            continue
        cov = _record_coverage_at_sector(rec, sector_bytes)
        _merge(read_cov if direction == "read" else write_cov, (die, alloc, ver), cov)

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
    meta = dict(spec.metadata) if (spec is not None and spec.metadata) else {}
    res_work = meta.get("resource_work") if isinstance(meta.get("resource_work"), Mapping) else {}
    for key, val in res_work.items():
        tok = str(key or "").strip().lower()
        amt = float(val or 0.0)
        if amt <= 0.0:
            continue
        if tok == "h2d" or tok.startswith(_HOST_SOLO_H2D_PREFIX):
            h2d = max(h2d, amt)
        elif tok == "d2h" or tok.startswith(_HOST_SOLO_D2H_PREFIX):
            d2h = max(d2h, amt)
    mf_call = meta.get("memfabric_call")
    if isinstance(mf_call, Mapping):
        mf_dir = str(mf_call.get("direction") or "").strip().lower()
        mf_bytes = float(mf_call.get("payload_bytes", 0.0) or 0.0)
        if mf_dir == "h2d" and mf_bytes > 0.0:
            h2d = max(h2d, mf_bytes)
        elif mf_dir == "d2h" and mf_bytes > 0.0:
            d2h = max(d2h, mf_bytes)
    h2d = max(h2d, float(meta.get("h2d_bytes", 0.0) or 0.0))
    d2h = max(d2h, float(meta.get("d2h_bytes", 0.0) or 0.0))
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
    dies = tuple(case.machine.dies or ())
    if not dies:
        return None
    if occ.rank is not None:
        for die in dies:
            if int(die.rank) == int(occ.rank):
                return die
    par = case.runtime.parallel
    tp = max(1, int(par.tp or 1) * int(par.pcp or 1))
    pp = max(1, int(par.pp or 1))
    idx = (int(occ.replica) * pp + int(occ.stage)) * tp
    return dies[idx] if 0 <= idx < len(dies) else dies[0]


def _resolve_hbm_direction(
    meta: Mapping[str, Any], total: float, work_read: float, work_write: float,
    read_obs: Sequence[TensorRangeObligation], write_obs: Sequence[TensorRangeObligation],
    records: Sequence[DirectionalAccessRecord | Mapping[str, object]],
) -> tuple[float, float, float]:
    if read_obs or write_obs or records:
        per_die = _union_directional_hbm_by_die(read_obs, write_obs, records)
        read = float(sum(r for r, _ in per_die.values()))
        write = float(sum(w for _, w in per_die.values()))
        return read, write, read + write
    if "hbm_read_bytes" in meta or "hbm_write_bytes" in meta:
        read = float(meta.get("hbm_read_bytes") or 0.0)
        write = float(meta.get("hbm_write_bytes") or 0.0)
        return read, write, read + write
    if work_read > 0 or work_write > 0:
        return work_read, work_write, work_read + work_write
    if "read_bytes" in meta or "write_bytes" in meta:
        read = float(meta.get("read_bytes") or 0.0)
        write = float(meta["write_bytes"] or 0.0) if "write_bytes" in meta else max(0.0, total - read)
        return read, write, read + write
    return total, 0.0, total


def _hbm_read_write_l2(
    spec: OpSpec | None,
    *,
    work_items: Sequence[WorkItem] = (),
) -> tuple[float, float, float, float, float, float, float]:
    meta = dict(spec.metadata) if (spec is not None and spec.metadata) else {}
    res_work = meta.get("resource_work") if isinstance(meta.get("resource_work"), Mapping) else {}
    mte2 = (
        float((spec.mte2_bytes if spec is not None else 0.0) or 0.0)
        + float(res_work.get("mte2_aic", 0.0) or 0.0)
        + float(res_work.get("mte2_aiv", 0.0) or 0.0)
    )
    mte3 = float((spec.mte3_bytes if spec is not None else 0.0) or 0.0)
    fixpipe = float(meta.get("fixpipe_bytes", 0.0) or 0.0) + float(res_work.get("fixpipe", 0.0) or 0.0)
    hbm_total = float(spec.hbm_bytes if spec is not None else 0.0)
    raw_write = mte3 + fixpipe
    copy_total = mte2 + raw_write

    read_obs, write_obs, dir_records = _extract_spec_directional_hbm(spec)
    dir_work_r = sum(
        float(val or 0.0)
        for key, val in res_work.items()
        if str(key or "").strip().lower() in _HBM_READ_WORK_KEYS and float(val or 0.0) > 0.0
    )
    dir_work_w = sum(
        float(val or 0.0)
        for key, val in res_work.items()
        if str(key or "").strip().lower() in _HBM_WRITE_WORK_KEYS and float(val or 0.0) > 0.0
    )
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
        meta, hbm_total, dir_work_r, dir_work_w, read_obs, write_obs, dir_records,
    )

    if "l2_hit_rate" in meta and meta["l2_hit_rate"] is not None:
        l2_hit = max(0.0, min(1.0, float(meta["l2_hit_rate"])))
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
    rc_bytes: Counter[str] = Counter()
    for row in op_rows:
        die_obj = _resolve_die_for_occ(case, row.occurrence)
        for direction, payload in (("h2d", float(row.h2d_bytes or 0.0)), ("d2h", float(row.d2h_bytes or 0.0))):
            if payload <= 0.0:
                continue
            if machine is not None and die_obj is not None:
                dem = host_transfer_demand(machine, die_obj, direction, payload)
                rc_bytes.update({name: float(amt) for name, amt in dem.items()
                                 if name.startswith(_HOST_RC_PIPE_PREFIX) and amt > 0})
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
        rate_bps = float(host_rates.get(f"{direction}_rc_physical_ceiling_bps", 0.0) or 0.0)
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
    peaks_by_stage: Mapping[int, Mapping[str, Any]] | None,
) -> None:
    """Replace per-die additive HBM sums with exact directional interval-union compulsory cuts."""
    by_stage_reads: dict[tuple[int, int], list[TensorRangeObligation]] = defaultdict(list)
    by_stage_writes: dict[tuple[int, int], list[TensorRangeObligation]] = defaultdict(list)
    by_stage_records: dict[tuple[int, int], list[Any]] = defaultdict(list)
    by_stage_deduct: dict[tuple[int, int], dict[tuple[int, int, int | None], list[int]]] = defaultdict(dict)

    for row, dem in zip(op_rows, per_op_demands_ns, strict=False):
        occ = row.occurrence
        stage_key = (int(occ.replica), int(occ.stage))
        r_obs, w_obs, dir_recs = _extract_spec_directional_hbm(row.op_spec)
        if r_obs or w_obs or dir_recs:
            by_stage_reads[stage_key].extend(r_obs)
            by_stage_writes[stage_key].extend(w_obs)
            by_stage_records[stage_key].extend(dir_recs)
            occ_key = (stage_key[0], stage_key[1], occ.rank)
            pair = by_stage_deduct[stage_key].setdefault(occ_key, [0, 0])
            pair[0] += int(dem.get("hbm_read", 0))
            pair[1] += int(dem.get("hbm_write", 0))

    interval_stages = set(by_stage_reads) | set(by_stage_writes) | set(by_stage_records)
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
            by_stage_reads.get(stage_key, ()),
            by_stage_writes.get(stage_key, ()),
            by_stage_records.get(stage_key, ()),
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


def _project_evaluated_step_bounds(
    op_rows: Sequence[OperatorExportRow],
    per_op_demands_ns: Sequence[Mapping[str, int]],
    *,
    step_eval: StepEvaluation | None,
    step_span_ns: int | None = None,
    evaluated_l_star_ns: int | None = None,
    evaluated_cert_valid: bool | None = None,
    case: Case | None = None,
    peaks_by_stage: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[int, bool, tuple[str, ...]]:
    """Project evaluated step bounds per die + shared RootComplex + directed transport obligations."""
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
    eff_case = case if case is not None else (step_eval.effective_case if step_eval is not None else None)
    local_by_die: dict[tuple[int, int, int | None], dict[str, int]] = {}
    op_min_by_occ: dict[OpOccurrence, int] = {}
    preds_by_occ: dict[OpOccurrence, tuple[OpOccurrence, ...]] = {}
    for row, dem in zip(op_rows, per_op_demands_ns, strict=False):
        occ = row.occurrence
        die_key = (int(occ.replica), int(occ.stage), occ.rank)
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
    has_evaluated_transport = bool(
        step_eval is not None
        and (
            bool(step_eval.transport_obligations)
            or any(
                r.transport_obligations is not None
                or r.transport_bound_ms is not None
                for r in step_eval.operators
            )
        )
    )
    if has_evaluated_transport and step_eval is not None:
        tb_summary = step_transport_bound_ms(step_eval)
        transport_ns = inward_floor_ns(
            Fraction(max(0.0, float(tb_summary.get("bound_ms", 0.0) or 0.0))) * NS_PER_MS
        )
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
    l_star_ns = int(evaluated_l_star_ns) if use_evaluated else projected_l_star_ns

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
    oid = str(op_id or "")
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
    group_members: Mapping[tuple[Any, ...], Sequence[OpOccurrence]],
    group_collapsed_occ: Mapping[tuple[Any, ...], OpOccurrence],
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
            for p in preds_by_occ.get(m, ()):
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

        new_preds = list(dict.fromkeys(
            p for p in safe_preds if p not in member_set and p != collapsed_occ
        ))
        for m in members:
            for p in preds_by_occ.get(m, ()):
                succs_by_occ.get(p, set()).discard(m)
            preds_by_occ.pop(m, None)
            succs_by_occ.pop(m, None)
        preds_by_occ[collapsed_occ] = new_preds
        succs_by_occ[collapsed_occ] = ext_succs
        for p in new_preds:
            if p in preds_by_occ and p != collapsed_occ:
                succs_by_occ[p].add(collapsed_occ)
        for succ in ext_succs:
            preds_by_occ[succ] = list(dict.fromkeys(
                collapsed_occ if p in member_set else p
                for p in preds_by_occ.get(succ, ())
            ))

    rebuilt: list[OperatorExportRow] = []
    for row in out_rows:
        raw_preds = preds_by_occ.get(row.occurrence, list(row.predecessors))
        clean_preds = tuple(dict.fromkeys(
            renamed_occ.get(p, p)
            for p in raw_preds
            if renamed_occ.get(p, p) != row.occurrence
        ))
        rebuilt.append(replace(row, predecessors=clean_preds) if clean_preds != row.predecessors else row)
    return rebuilt


def _collapse_micro_split_ops(
    rows: list[OperatorExportRow],
    demands: list[dict[str, int]],
) -> tuple[list[OperatorExportRow], list[dict[str, int]]]:
    """[Cohesive-Pipeline] Preserve exact work and dependencies when collapsing micro-split display rows."""
    out_rows: list[OperatorExportRow] = []
    out_demands: list[dict[str, int]] = []
    group_pos: dict[tuple[Any, ...], int] = {}
    group_counts: dict[tuple[Any, ...], int] = {}
    group_is_recover: dict[tuple[Any, ...], bool] = {}
    group_members: dict[tuple[Any, ...], list[OpOccurrence]] = {}
    group_collapsed_occ: dict[tuple[Any, ...], OpOccurrence] = {}
    renamed_occ: dict[OpOccurrence, OpOccurrence] = {}
    for row, dem in zip(rows, demands, strict=False):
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
        key = (row.archetype_id, int(occ.replica), int(occ.stage), occ.rank, collapsed_id)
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
                layer=None if is_recover_ssm else row.layer,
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
            gap_ratio=(new_dur / new_l_star) if new_l_star > 0.0 else None,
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
                    gap_ratio=None if fully_hidden else ((per_call_dur / per_call_lstar) if per_call_lstar > 0.0 else None),
                    roofline_efficiency=eff,
                    ascend_kernel=_RECOVER_SSM_KERNEL_NAME,
                    logical_role=clean_role or row_cur.logical_role,
                )
        out_rows = _contract_collapsed_dag_preds(rows, out_rows, group_members, group_collapsed_occ, renamed_occ)
    return out_rows, out_demands


def _resolved_execution_dtype(spec: OpSpec | None) -> str:
    """Read resolved execution Cube/compute precision from a prepared ``OpSpec``."""
    if spec is None:
        return ""
    meta = dict(spec.metadata) if spec.metadata else {}
    exec_dt = str(meta.get("execution_compute_format") or "").strip()
    if exec_dt:
        return exec_dt
    return str(spec.dtype or "").strip()


def _timeline_to_raw_records(
    timeline: Sequence[OperatorSequenceRow], *, case: Case,
    op_spec_by_occ: Mapping[OpOccurrence, OpSpec],
    step_transport_obligations: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    step_obs = step_transport_obligations if isinstance(step_transport_obligations, Mapping) else {}
    records: list[dict[str, Any]] = []
    for row in timeline:
        occ = row.occurrence
        spec = row.op_spec or op_spec_by_occ.get(occ)
        kb = row.kernel_binding
        prec_abi = row.precision_abi or (spec.precision_abi if spec is not None else None)
        recipe = str(row.recipe or (spec.recipe if spec is not None else ""))
        row_obs = row.transport_obligations
        if row_obs is None and step_obs:
            row_obs = lookup_step_transport_obligation(step_obs, occ)
        records.append({
            "ordinal": row.ordinal,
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
            "reshard_action": row.reshard_action,
            "transport_bound_ms": row.transport_bound_ms,
            "start_us": max(0.0, float(row.start_ms or 0.0) * US_PER_MS),
            "end_us": max(0.0, float(row.end_ms or row.start_ms or 0.0) * US_PER_MS),
        })
    return records


def _filter_barriers_and_rewire_preds(
    records: Sequence[Mapping[str, Any]],
    *,
    protected_occurrences: frozenset[OpOccurrence] = frozenset(),
) -> list[dict[str, Any]]:
    return resolve_barrier_predecessors(
        records,
        protected_occurrences=protected_occurrences,
        barrier_eps_us=OVERLAP_EXPOSED_EPS_US,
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
        s_ns = max(0, int(round(float(row.start_us) * NS_PER_US)))
        e_ns = max(s_ns, int(round(float(row.end_us) * NS_PER_US)))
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
        dur_ns = max(0, int(round(float(row.dur_us) * NS_PER_US)))
        exp_ns = max(0, int(res.exposed_ns_by_op.get(oid, 0)))
        total_exposed_ns += exp_ns
        exp_us = float(exp_ns) / NS_PER_US
        fully_hidden = (iv_dur_ns > 0 or dur_ns > 0) and exp_ns == 0
        masker = res.masked_by.get(oid, "") if (iv_dur_ns > exp_ns) else ""
        b_disp = f"Overlapped by {masker} (0 exposed)" if (fully_hidden and masker) else row.bound_display
        out_rows.append(replace(
            row,
            dur_ns=dur_ns,
            exposed_ns=exp_ns,
            exposed_dur_us=exp_us,
            is_overlapped=fully_hidden,
            masked_by=masker,
            gap_us=0.0 if fully_hidden else max(0.0, row.dur_us - row.l_star_lean_us),
            gap_ratio=None if fully_hidden else ((row.dur_us / row.l_star_lean_us) if row.l_star_lean_us > 0.0 else None),
            bound_display=b_disp,
        ))
        spans_ns[row.archetype_id] += exp_ns
    idle_or_wait_ns = max(0, step_span_ns - total_exposed_ns)
    updated_archs = tuple(
        replace(
            a,
            single_span_us=float(spans_ns.get(a.archetype_id, 0)) / (NS_PER_US * float(max(1, a.repeat_count))),
        )
        for a in archetypes
    )
    return out_rows, updated_archs, step_span_ns, idle_or_wait_ns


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
    if row.model_scope == "draft":
        m_step = _DRAFT_STEP_PREFIX_RE.match(row.op_id)
        step_suffix = f"_step{m_step.group(1)}" if (multi_draft_step and m_step is not None) else ""
        if row.archetype_id == "draft_context_kv" and row.layer is not None and row.layer >= 0:
            return (f"draft_context_kv{step_suffix}", int(row.layer))
        if row.archetype_id == "draft_arch_0" and row.layer is not None and row.layer >= 0:
            return (f"draft{step_suffix}", int(row.layer))
        if row.archetype_id in {"draft_pre", "draft_tail"}:
            return (f"{row.archetype_id}{step_suffix}", -1)
        return None
    if row.layer is not None and row.layer >= 0:
        return (row.model_scope, int(row.layer))
    return None


def _micro_collapsed_site(row: OperatorExportRow) -> str:
    match = _RECURRENT_MICRO_PATTERN.match(row.op_id)
    if match is None and row.archetype_id == "target_tail":
        match = _RECOVER_SSM_MICRO_PATTERN.match(row.op_id)
    if match is None:
        return ""
    collapsed_id = f"{match.group(1)}.{match.group(2)}" if match.group(1) else str(match.group(2))
    return strip_op_prefix(collapsed_id)


def _extract_per_layer_timings(
    rows: Sequence[OperatorExportRow],
    layer_plans: Sequence[LayerPlan] = (),
    *,
    demands_ns: Sequence[Mapping[str, int]] = (),
) -> dict[tuple[str, int], dict[str, Any]]:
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
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for key, l_items in by_layer.items():
        min_s = min(r.start_us for r, _ in l_items)
        max_e = max(r.end_us for r, _ in l_items)
        op_map: dict[str, tuple[float, float]] = {}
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
                    micro_duration / micro_lstar if micro_lstar else None,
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
    for row, dem in zip(rows, demands_ns, strict=False):
        if row.op_id.startswith("rewrite:") and row.absorbed_source_ops:
            site = "rewrite_fused:" + "+".join(
                strip_op_prefix(src) for src in row.absorbed_source_ops
            )
        else:
            site = strip_op_prefix(row.op_id)
        occ = row.occurrence
        groups.setdefault((row.archetype_id, int(occ.replica), int(occ.stage), occ.rank, site), []).append((row, dem))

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
        layer_idxs = [int(m[0].layer) for m in members if m[0].layer is not None]
        durs_us = [float(m[0].dur_us) for m in members if m[0].layer is not None]
        blk_sz = block_by_layer.get(layer_idxs[0], 0) if layer_idxs else 0
        depth_note = format_attnres_depth_note(
            rep.op_id, layer_idxs, durs_us, blk_sz,
            total_target_layers=total_target_layers, family=rep.family,
        )
        role_txt = rep.logical_role
        if depth_note and depth_note not in role_txt:
            role_txt = f"{role_txt} [{depth_note}]" if role_txt else depth_note
        eff = min(1.0, avg_lstar_us / avg_dur_us) if (avg_dur_us > 0.0 and avg_lstar_us > 0.0) else rep.roofline_efficiency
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
            l_star_ns=tot_lstar_ns,
            l_star_lean_us=avg_lstar_us,
            gap_us=0.0 if fully_hidden else max(0.0, avg_dur_us - avg_lstar_us),
            gap_ratio=None if fully_hidden else ((avg_dur_us / avg_lstar_us) if avg_lstar_us > 0.0 else None),
            roofline_efficiency=eff,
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
        folded_demands.append(sum_dem)  # type: ignore[arg-type]
        arch_exposed_ns[arch_id] += tot_exp_ns

    updated_archs = tuple(
        replace(
            a,
            single_span_us=float(arch_exposed_ns.get(a.archetype_id, 0)) / (NS_PER_US * float(max(1, a.repeat_count))),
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
            cnt = sched_counts.get(arch.archetype_id, 0)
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
        target_rep = expanded_targets.get(entry.archetype_id, 0)
        if target_rep > 0:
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
    rows: list[OperatorExportRow],
    demands: list[dict[str, int]],
    archetypes: Sequence[LayerArchetypeSpec],
) -> tuple[list[OperatorExportRow], list[dict[str, int]]]:
    arch_order = {arch.archetype_id: idx for idx, arch in enumerate(archetypes)}
    paired = sorted(
        zip(rows, demands, strict=False),
        key=lambda item: (arch_order.get(item[0].archetype_id, ARCHETYPE_ORDER_FALLBACK), item[0].ordinal),
    )
    return (
        [replace(row, ordinal=new_ord) for new_ord, (row, _) in enumerate(paired)],
        [dem for _, dem in paired],
    )


def _compute_network_efficiency_summary(
    rows: Sequence[OperatorExportRow],
    step_span_us: float,
    peaks: Mapping[str, Any],
    *,
    active_stage_count: int = 1,
    peaks_by_stage: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[float, float, float, float, float, dict[str, float], dict[str, dict[str, float]]]:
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

    by_bound_dur: dict[str, float] = defaultdict(float)
    by_bound_cnt: dict[str, int] = defaultdict(int)
    by_bound_eff: dict[str, list[float]] = defaultdict(list)
    exposed_us = {"memory": 0.0, "cube": 0.0, "vector": 0.0, "communication": 0.0}
    total_scaled_dur = 0.0
    category = {
        "memory_bound": "memory", "cube_bound": "cube", "vector_bound": "vector",
        "link_bound": "communication", "host_h2d_bound": "communication",
    }
    for r in rows:
        scaled = r.exposed_dur_us * r.repeat_count
        total_scaled_dur += scaled
        by_bound_dur[r.dominant_bound] += scaled
        by_bound_cnt[r.dominant_bound] += r.repeat_count
        if r.roofline_efficiency is not None:
            by_bound_eff[r.dominant_bound].append(r.roofline_efficiency)
        resource = category.get(r.dominant_bound)
        if resource is not None:
            exposed_us[resource] += scaled

    bottleneck_mix: dict[str, dict[str, float]] = {}
    for b_key in ("memory_bound", "cube_bound", "vector_bound", "link_bound", "host_h2d_bound", "launch_bound"):
        dur_b = by_bound_dur.get(b_key, 0.0)
        effs = by_bound_eff.get(b_key, [])
        bottleneck_mix[b_key] = {
            "count": float(by_bound_cnt.get(b_key, 0)),
            "duration_us": dur_b,
            "share_pct": (100.0 * dur_b / total_scaled_dur) if total_scaled_dur > 0.0 else 0.0,
            "roofline_eff_pct": (sum(effs) / len(effs) * 100.0) if effs else 0.0,
        }
    tot_l_star = sum(r.l_star_lean_us * r.repeat_count for r in rows)
    net_roof = min(100.0, 100.0 * tot_l_star / step_span_us) if step_span_us > 0.0 else 0.0
    return cube_mfu, vec_mfu, hbm_mbu, link_util, net_roof, exposed_us, bottleneck_mix


def _finalize_ranked_rows(
    prelim_rows: Sequence[OperatorExportRow], observations_path: str | Path | None,
) -> tuple[tuple[OperatorExportRow, ...], list[int], ReconciliationSummary | None]:
    rank_order = sorted(
        range(len(prelim_rows)),
        key=lambda i: (-(prelim_rows[i].gap_us * prelim_rows[i].repeat_count), -(prelim_rows[i].gap_ratio or 0.0), prelim_rows[i].ordinal),
    )
    rank_by_idx = {idx: pos + 1 for pos, idx in enumerate(rank_order)}
    reconciled: dict[OpOccurrence, ReconciledKernelGroup] = {}
    reconcile_summary: ReconciliationSummary | None = None
    if observations_path is not None:
        obs_kernels, explicit_map = load_observation_bundle(observations_path)
        reconciled, reconcile_summary = reconcile_operators_with_kernels(
            prelim_rows, obs_kernels, explicit_map=explicit_map, source_label=Path(observations_path).name,
        )
    final_rows: list[OperatorExportRow] = []
    for idx, item in enumerate(prelim_rows):
        group = reconciled.get(item.occurrence)
        final_rows.append(replace(
            item,
            gap_radar_rank=rank_by_idx[idx],
            measured_kernels=group.kernels if group is not None else (),
            measured_sum_us=group.measured_sum_us if group is not None else None,
            ape_pct=group.ape_pct if group is not None else None,
            binding_state=BINDING_STATE_MEASURED if group is not None else item.binding_state,
        ))
    return tuple(final_rows), rank_order, reconcile_summary


def _resolve_op_submodule(
    rec: Mapping[str, Any], struct_node: Mapping[str, Any] | None, lp: LayerPlan | None, arch_scope: str,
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
        if resource == "cube" and item.dtype:
            m_flops.append((item.dtype, item.amount))
    return (
        totals["cube"], tuple(m_flops), totals["vector"], totals["hbm"],
        totals["mte2"], totals["mte3"], totals["link"],
    )


def _inherit_fused_submodule(
    absorbed: Sequence[str],
    op_spec_by_key: Mapping[tuple[int, str], OpSpec],
    struct_by_occ: Mapping[tuple[int, int, str], Mapping[str, Any]],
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
        s_rec = {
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


def _resolve_row_work_metrics(
    rec: Mapping[str, Any],
    spec: OpSpec | None,
) -> tuple[float, Sequence[tuple[str, float]], float, float, float, float, float, float, float, float, float, float, float]:
    """Retain occurrence work independently of the directional HBM receipt."""
    work_items = rec["work"]
    flops = float((spec.flops if spec is not None else 0.0) or 0.0)
    matrix_flops: tuple[tuple[str, float], ...] = _normalize_matrix_flops(
        spec.matrix_flops if spec is not None else None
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
        _, matrix_flops, *_ = _extract_work_items(work_items)
    return (
        flops, matrix_flops, vec_ops, link_bytes, hbm_r, hbm_w, hbm_tot,
        mte2, mte3, fixpipe, l2_hit, h2d_bytes, d2h_bytes,
    )


def _native_binding_from_pipeline(pipe: FusedPipelineDescriptor | None) -> dict[str, Any] | None:
    """Extract verified native kernel boundary metadata from a finalized ``FusedPipelineDescriptor``."""
    if pipe is None:
        return None
    impl = str(pipe.implementation or "").strip()
    if not impl or impl.startswith((_REWRITE_FORMULA_PREFIX, "rewrite_")):
        return None
    src = pipe.sources[0] if pipe.sources else None
    low = impl.lower()
    if low.startswith("aclnn"):
        return {
            "symbol": impl, "backend": "cann_aclnn", "readiness": "shipping",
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
    rec: Mapping[str, Any],
    desc: Any,
    pipe: FusedPipelineDescriptor | None,
    meta: Mapping[str, Any],
    absorbed: Sequence[str],
) -> tuple[str, str, str, bool, str, bool, str]:
    """Project read-only binding state and kernel identity for fused rewrite pipelines."""
    pipe_impl = str(pipe.implementation or "") if pipe is not None else ""
    is_unbound_fused = bool(
        pipe_impl.startswith(_REWRITE_FORMULA_PREFIX)
        or (bool(meta.get("target_rewrite_fused")) and not desc.is_shipping_abi)
    )
    is_unbound_ext = bool(
        meta.get("abi_variant_extension")
        and desc.needs_new_kernel
        and not desc.is_shipping_abi
    )
    op_binding = str(meta.get("binding_state") or "").strip() or (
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


def _build_prelim_operator_rows(
    filtered_records: Sequence[Mapping[str, Any]],
    *,
    eff_case: Case,
    archetypes: Sequence[LayerArchetypeSpec],
    rep_lp_by_idx: Mapping[int, Any],
    use_archetype_dedup: bool,
    sources_by_occ: Mapping[OpOccurrence, Sequence[Any]],
    struct_by_occ: Mapping[tuple[int, int, str], Mapping[str, Any]],
    subgraph_by_occ: Mapping[tuple[int, int, str], Mapping[str, Any]],
    tail_closure: frozenset[OpOccurrence] = frozenset(),
    pipeline_by_occ: Mapping[OpOccurrence, FusedPipelineDescriptor] = (),
    op_spec_by_key: Mapping[tuple[int, str], OpSpec] = (),
) -> tuple[list[OperatorExportRow], list[dict[str, int]], dict[int, dict[str, Any]]]:
    """[Cohesive-Pipeline] Assemble unfolded per-op export rows, physical work, and resource demand vectors."""
    archetypes_by_id = {a.archetype_id: a for a in archetypes}
    target_arch_by_rep_layer = {
        full_idx: a for a in archetypes if a.scope == "target" for full_idx in a.layer_indices
    }
    peaks_by_sr: dict[tuple[int, int], dict[str, Any]] = {}
    peaks_by_stage: dict[int, dict[str, Any]] = {}
    prelim_rows: list[OperatorExportRow] = []
    demands_ns: list[dict[str, int]] = []
    pipe_map = dict(pipeline_by_occ)
    del use_archetype_dedup
    for rec in filtered_records:
        occ: OpOccurrence = rec["occurrence"]
        spec: OpSpec | None = rec["spec"]
        pipe = pipe_map.get(occ)
        meta = dict(spec.metadata) if (spec is not None and spec.metadata) else {}
        absorbed = tuple(dict.fromkeys((
            *(str(x) for x in (pipe.absorbed_source_op_ids if pipe is not None else ())),
            *(str(x) for x in (meta.get("absorbed_source_ops") or meta.get("fused_from") or ())),
        )))
        sr_key = (int(occ.stage), int(occ.replica))
        if sr_key not in peaks_by_sr:
            peaks_by_sr[sr_key] = _die_peaks_for_stage(eff_case, occ.stage, occ.replica)
        peaks = peaks_by_sr[sr_key]
        if int(occ.stage) not in peaks_by_stage or int(occ.replica) == 0:
            peaks_by_stage[int(occ.stage)] = peaks
        arch = _assign_op_archetype(
            rec["op_id"], spec, archetypes_by_id, target_arch_by_rep_layer,
            occurrence=occ, tail_closure=tail_closure, absorbed_source_ops=absorbed,
        )
        lp = rep_lp_by_idx.get(arch.rep_layer_index) if (arch.scope == "target" and arch.rep_layer_index is not None) else None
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
        submodule = (
            _inherit_fused_submodule(
                absorbed, op_spec_by_key, struct_by_occ, lp, arch.scope,
                replica=int(occ.replica), stage=int(occ.stage),
            )
            if (spec is None and absorbed)
            else _resolve_op_submodule(rec, s_node, lp, arch.scope)
        )
        stream_idx = classify_stream_index(rec["stream"], rec["family"], rec["op_id"])
        dur_us = max(0.0, float(rec["end_us"]) - float(rec["start_us"]))
        (
            flops, matrix_flops, vec_ops, link_bytes, hbm_r, hbm_w, hbm_tot,
            mte2, mte3, fixpipe, l2_hit, h2d_bytes, d2h_bytes,
        ) = _resolve_row_work_metrics(rec, spec)
        die_obj = _resolve_die_for_occ(eff_case, occ)
        host_node_id = int(die_obj.node) if die_obj is not None else 0
        host_rc_id = str(die_obj.root_complex_id or "rc0") if die_obj is not None else ""
        op_demand, cube_peak = _op_lean_resource_demands_ns(
            flops=flops, vector_ops=vec_ops, hbm_read=hbm_r, hbm_write=hbm_w,
            link_bytes=link_bytes, dtype=rec["dtype"], peaks=peaks,
            matrix_flops=matrix_flops,
            transport_bound_ms=rec.get("transport_bound_ms"),
            transport_obligations=rec.get("transport_obligations"),
            h2d_bytes=h2d_bytes,
            d2h_bytes=d2h_bytes,
        )
        op_demand_max_ns = max((int(v) for v in op_demand.values()), default=0)
        l_star_us = float(op_demand_max_ns) / NS_PER_US
        dom_bound, roof_eff = _classify_dominant_bound(op_demand, dur_us, link_bytes)
        desc = resolve_ascend_kernel_identity(
            rec["op_id"], spec, rec["family"], rec["recipe"], rec["shape"], rec["dtype"],
            eff_case, lp, sources_by_occ.get(occ, ()),
            struct_node=s_node, subgraph_info=sg_info,
            native_binding=_native_binding_from_pipeline(pipe) if spec is None else None,
            kernel_binding=rec.get("kernel_binding"),
        )
        sem_atoms = extract_semantic_atoms(
            rec["op_id"], rec["family"], rec["recipe"], absorbed, metadata=meta,
        )
        comm_dom = resolve_comm_domain_tag(rec["op_id"], rec["family"], rec["recipe"], meta, eff_case)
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
            _resolve_row_fusion_binding(rec, desc, pipe, meta, absorbed)
        )
        demands_ns.append(op_demand)
        row_dur_ns = max(0, int(round(dur_us * NS_PER_US)))
        row_l_star_ns = max(0, int(op_demand_max_ns))
        h2d_svc_bps = peaks.get("h2d_service_bps")
        h2d_phys_bps = float(peaks.get("h2d_physical_ceiling_bps", 0.0) or 0.0)
        row_extras = _filter_dataclass_kwargs(
            _OP_ROW_FIELDS,
            {
                "is_shipping_abi": is_shipping_abi,
                "dur_ns": row_dur_ns,
                "exposed_ns": row_dur_ns,
                "l_star_ns": row_l_star_ns,
                "opt_pillar": opt_pillar,
                "kernel_binding": rec.get("kernel_binding"),
                "precision_abi": rec.get("precision_abi"),
                "op_spec": spec,
                "h2d_bytes": h2d_bytes,
                "d2h_bytes": d2h_bytes,
                "host_node_id": host_node_id,
                "host_root_complex_id": host_rc_id,
                "h2d_service_bw_gbps": (float(h2d_svc_bps) / BYTES_PER_GB) if h2d_svc_bps else None,
                "h2d_physical_ceiling_gbps": (h2d_phys_bps / BYTES_PER_GB) if h2d_phys_bps > 0.0 else None,
                "h2d_rate_source": str(peaks.get("h2d_source") or ""),
            },
        )
        prelim_rows.append(OperatorExportRow(
            ordinal=len(prelim_rows), occurrence=occ, op_id=rec["op_id"],
            layer=layer_idx, layer_label=arch.title, submodule=submodule,
            family=rec["family"], recipe=rec["recipe"], implementation=ascend_kernel,
            stream=rec["stream"], stream_index=stream_idx,
            task_type=classify_task_type(rec["family"], flops, vec_ops, link_bytes),
            shape=rec["shape"], dtype=rec["dtype"], predecessors=rec["predecessors"],
            start_us=float(rec["start_us"]), end_us=float(rec["end_us"]), dur_us=dur_us,
            flops=flops, vector_ops=vec_ops,
            hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w, hbm_total_bytes=hbm_tot,
            mte2_bytes=mte2, mte3_bytes=mte3, fixpipe_bytes=fixpipe,
            link_bytes=link_bytes, l2_hit_pct=l2_hit, dominant_bound=dom_bound,
            l_star_lean_us=l_star_us, gap_us=dur_us - l_star_us,
            gap_ratio=(dur_us / l_star_us) if l_star_us > 0.0 else None,
            gap_radar_rank=0, roofline_efficiency=roof_eff, absorbed_source_ops=absorbed,
            archetype_id=arch.archetype_id, archetype_title=arch.title,
            model_scope=arch.scope, repeat_count=1,
            logical_role=desc.logical_role, ascend_kernel=ascend_kernel,
            kernel_backend=desc.kernel_backend, kernel_status=kernel_status,
            source_ref=desc.source_ref, tensor_contract=desc.tensor_contract,
            exposed_dur_us=dur_us, cube_peak_flops_per_s=cube_peak,
            bound_display=BOUND_DISPLAY_LABELS.get(dom_bound, dom_bound),
            needs_new_kernel=needs_new_kernel, new_kernel_spec=new_kernel_spec,
            canonical_op_key=desc.canonical_op_key,
            semantic_atoms=sem_atoms, comm_domain_tag=comm_dom,
            binding_state=op_binding,
            **row_extras,
        ))
    return prelim_rows, demands_ns, peaks_by_stage


def _resolve_deployment_mode(parsed: Case, phase: str) -> str:
    meta = dict(parsed.runtime.metadata)
    spine = meta.get("single_spine") or {}
    explicit = str(
        meta.get("deployment_mode")
        or spine.get("deployment_mode")
        or meta.get("deployment_role")
        or meta.get("deployment")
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
    if prefix_mode in {"shared", "pooled"} or bool(meta.get("kv_pooled")):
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
    )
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
        )
        expected += accepted
    return proposals, expected / len(active)


def _extract_scenario_meta(
    parsed: Case, step_req: StepRequest, final_rows: Sequence[OperatorExportRow],
) -> dict[str, Any]:
    meta = dict(parsed.runtime.metadata)
    topo_opts = dict(parsed.machine.topology_options or ())
    topology_preset = str(topo_opts.get("topology_preset") or "")
    reqs = parsed.workload.requests
    prompt_toks = int(reqs[0].prompt_tokens) if reqs else int(step_req.context or DEFAULT_SCENARIO_PROMPT_TOKENS)
    output_toks = int(reqs[0].output_tokens) if reqs else int(DEFAULT_SCENARIO_OUTPUT_TOKENS)
    spec_tokens = int(meta.get("draft_proposal_tokens", 0) or 0)
    draft_mode = str(meta.get("draft_mode") or "").strip().lower()
    aux = parsed.model.auxiliary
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
        q_width, avg_accepted = _resolve_speculative_tokens(
            parsed, output_budget=output_toks, tokens_per_seq=step_req.tokens,
            emitted_tokens_per_seq=None,
        )
        proposals = min(proposals, q_width - 1)
    else:
        avg_accepted = float(max(1, step_req.tokens))
    if proposals > 0:
        if draft_mode == "dspark" or (aux is not None and aux.dspark is not None):
            spec_method = "DSpark"
        else:
            spec_method = "MTP"
    else:
        spec_method = "None"

    exec_pol = meta.get("execution_policy") if isinstance(meta.get("execution_policy"), Mapping) else {}
    sp_enabled = bool(exec_pol.get("sp", False)) or any(
        "sp_gather" in r.op_id or "sp_shard" in r.op_id for r in final_rows
    )
    raw_tpot = parsed.slo.tpot_ms
    tpot_slo = float(raw_tpot) if raw_tpot is not None else None
    raw_ttft = parsed.slo.ttft_ms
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


def _normalize_bundle_sequences(
    sequences: int | Sequence[int], dp: int,
) -> tuple[int, int]:
    """Return ``(per_replica_peak_concurrency, cluster_concurrency)`` via ``cohort_sequence_counts``."""
    dp_n = max(1, int(dp))
    if isinstance(sequences, int):
        per_dp = max(1, int(sequences))
        return per_dp, max(1, per_dp * dp_n)
    counts = cohort_sequence_counts(sequences, range(dp_n))
    return max(1, max(counts.values(), default=1)), max(1, sum(counts.values()))


def _occurrence_stage_label(occ: OpOccurrence) -> str:
    rank = -1 if occ.rank is None else int(occ.rank)
    return f"r{int(occ.replica)}.p{int(occ.stage)}.d{rank}:{occ.op_id}"


def _build_stage_waterfall_entries(receipt: EngineStepReceipt) -> tuple[dict[str, Any], ...]:
    """Project canonical 4-stage ``EngineStepReceipt`` into exact int-ns telescoping entries."""
    entries: list[dict[str, Any]] = []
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
    applied_edits: Sequence[dict[str, Any]] = (),
) -> tuple[dict[str, Any], ...]:
    """Project realized fusion evidence from a committed evaluation."""
    receipts = list(applied_edits)
    seen_outputs = {f"rewrite:{edit['edit_id']}" for edit in applied_edits}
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
            "members": [str(m) for m in pipe.absorbed_source_op_ids],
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
        s_ns = max(0, int(round(float(row.start_us) * NS_PER_US)))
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
            gap_ratio=None if fully_hidden else ((dur_us / row.l_star_lean_us) if row.l_star_lean_us > 0.0 else None),
        ))
        spans_ns[row.archetype_id] += exp_ns
    step_span_ns = max(total_exp_ns, int(stage.span_ns))
    idle_or_wait_ns = max(0, step_span_ns - total_exp_ns)
    updated_archs = tuple(
        replace(
            a,
            single_span_us=float(spans_ns.get(a.archetype_id, 0)) / (NS_PER_US * float(max(1, a.repeat_count))),
        )
        for a in archetypes
    )
    return out_rows, updated_archs, step_span_ns, idle_or_wait_ns


def _select_final_receipt_stage(receipt: EngineStepReceipt) -> tuple[Any, Any, bool]:
    """Select the last committed waterfall stage and whether Stage 3 reverted to baseline."""
    stage0 = receipt.stage_for("before_merged")
    stage1 = receipt.stage_for("stage1_ops_config")
    stage2 = receipt.stage_for("stage2_unmerged_pr")
    stage3 = receipt.stage_for("stage3_target_after")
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
    raw_records: Sequence[Mapping[str, Any]],
    *,
    archetypes: Sequence[LayerArchetypeSpec],
    use_archetype_dedup: bool,
) -> tuple[list[dict[str, Any]], frozenset[OpOccurrence]]:
    del archetypes, use_archetype_dedup
    tail_closure = compute_acceptance_tail_closure(raw_records)
    filtered = _filter_barriers_and_rewire_preds(
        raw_records, protected_occurrences=tail_closure,
    )
    return filtered, tail_closure


def _apply_display_dtypes(
    rows: Sequence[OperatorExportRow],
    *,
    eff_case: Case,
    archetypes: Sequence[LayerArchetypeSpec],
    rep_lp_by_idx: Mapping[int, Any],
    op_spec_by_occ: Mapping[OpOccurrence, OpSpec],
    op_spec_by_key: Mapping[tuple[int, str], OpSpec],
) -> list[OperatorExportRow]:
    """Surface precision ABI display tags (e.g. ``mxfp4``) after Engine & target synthesis."""
    arch_by_id = {a.archetype_id: a for a in archetypes}
    out: list[OperatorExportRow] = []
    for row in rows:
        arch = arch_by_id.get(row.archetype_id)
        lp = (
            rep_lp_by_idx.get(arch.rep_layer_index)
            if (arch is not None and arch.scope == "target" and arch.rep_layer_index is not None)
            else None
        )
        spec = row.op_spec if row.op_spec is not None else op_spec_by_occ.get(row.occurrence)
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
    meta = dict(parsed.runtime.metadata)
    spec_tokens = int(meta.get("draft_proposal_tokens", 0) or 0)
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
        and parsed.model.auxiliary is not None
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
    applied_edit_receipts: tuple[dict[str, Any], ...] = (),
    reverted_to_native_baseline: bool = False,
    allow_unbound_formula: bool = True,
    top_k_radar: int = DEFAULT_GAP_RADAR_TOP_K,
    primitive_table: Any = None,
    handoff_tpot_ms: float | None = None,
    deployment_total_dies: int | None = None,
    pd_pool_summary: Mapping[str, Any] | None = None,
    serve_script_supplied: bool = False,
    co_design_opportunities: tuple[Any, ...] = (),
    va_serving_rules_summary: Mapping[str, Any] | None = None,
    struct_by_occ: Mapping[tuple[int, int, str], Mapping[str, Any]] | None = None,
    subgraph_by_occ: Mapping[tuple[int, int, str], Mapping[str, Any]] | None = None,
    fold_archetypes: bool = False,
) -> OriginReceipt:
    """[Cohesive-Pipeline] Finalize one evaluated step before report projection."""
    stage_waterfall: tuple[dict[str, Any], ...] = ()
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
            eff_eval = final_stage.step_eval
        if not eff_plan_digest:
            eff_plan_digest = str(final_stage.plan_sha256 or "")
        if not eff_plan_verified:
            eff_plan_verified = bool(final_stage.status == "committed" and final_stage.l_star_valid)
    if eff_eval is None:
        raise ModelingError(
            "export_bundle_requires_evaluated_receipt: "
            "pass step_eval/engine_step_receipt or call mindie_sim.reporting.build_export_bundle"
        )
    if not isinstance(eff_eval.effective_case, Case):
        raise ModelingError("step_evaluation_missing_effective_case")
    eff_dual_track: Any = (
        dual_track_bounds
        if dual_track_bounds is not None
        else (engine_step_receipt.dual_track_bounds if engine_step_receipt is not None else None)
    )
    if eff_dual_track is not None and not isinstance(eff_dual_track, DualTrackBoundSummary):
        raise ModelingError(f"export_bundle_dual_track_bounds_invalid:{type(eff_dual_track).__name__}")

    parsed, _track_name, step_req, seq_count, cluster_conc, include_draft = _resolve_bundle_step_context(
        case, request=request, step_eval=eff_eval,
    )
    eff_case = eff_eval.effective_case
    archetypes, full_schedule, rep_lp_by_idx, total_target_layers, total_draft_layers = (
        _discover_model_archetypes(eff_case, include_draft=include_draft)
    )
    use_archetype_dedup = bool(
        fold_archetypes and observations_path is None
        and (len(rep_lp_by_idx) < len(eff_case.model.layer_plans) or total_draft_layers > 1)
    )
    op_spec_by_occ: dict[OpOccurrence, OpSpec] = {
        row.occurrence: row.op_spec
        for row in eff_eval.operators
        if isinstance(row.op_spec, OpSpec)
    }
    op_spec_by_key: dict[tuple[int, str], OpSpec] = {
        (int(occ.replica), occ.op_id): spec
        for occ, spec in op_spec_by_occ.items()
    }
    sources_by_occ: dict[OpOccurrence, Sequence[Any]] = {
        row.occurrence: row.sources
        for row in eff_eval.operators
        if row.sources
    }
    rebound_primitive_table = (
        primitive_table if primitive_table is not None else eff_eval.primitive_table
    )
    raw_records = _timeline_to_raw_records(
        eff_eval.operators, case=eff_case, op_spec_by_occ=op_spec_by_occ,
        step_transport_obligations=eff_eval.transport_obligations,
    )
    filtered_records, tail_closure = _prepare_bundle_records(
        raw_records, archetypes=archetypes, use_archetype_dedup=use_archetype_dedup,
    )
    prelim_rows, demands_ns, peaks_by_stage = _build_prelim_operator_rows(
        filtered_records, eff_case=eff_case, archetypes=archetypes, rep_lp_by_idx=rep_lp_by_idx,
        use_archetype_dedup=use_archetype_dedup, sources_by_occ=sources_by_occ,
        struct_by_occ=(struct_by_occ or {}), subgraph_by_occ=(subgraph_by_occ or {}),
        tail_closure=tail_closure,
        pipeline_by_occ=_pipeline_map_from_eval(eff_eval),
        op_spec_by_key=op_spec_by_key,
    )
    prelim_rows, archetypes, unfolded_span_ns, unfolded_idle_ns = _attribute_full_bundle_stream0(
        prelim_rows, archetypes,
    )
    if final_stage is not None:
        prelim_rows, archetypes, unfolded_span_ns, unfolded_idle_ns = _apply_stage_exposed_ns(
            prelim_rows, archetypes, final_stage,
        )
        step_l_star_ns, step_cert_valid, step_tight_res = _project_evaluated_step_bounds(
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
        step_l_star_ns, step_cert_valid, step_tight_res = _project_evaluated_step_bounds(
            prelim_rows,
            demands_ns,
            step_eval=eff_eval,
            step_span_ns=unfolded_span_ns,
            case=eff_case,
            peaks_by_stage=peaks_by_stage,
        )

    eff_edit_receipts = applied_edit_receipts
    if not eff_edit_receipts and final_stage is not None and eff_plan_verified:
        eff_edit_receipts = _applied_pipeline_receipts(eff_eval.pipelines)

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
    prelim_rows, demands_ns = _collapse_micro_split_ops(prelim_rows, demands_ns)
    archetypes, full_schedule = _reconcile_draft_schedule_repeats(
        archetypes, full_schedule, prelim_rows, draft_steps=draft_steps,
    )
    prelim_rows, demands_ns = _reorder_rows_by_archetype(prelim_rows, demands_ns, archetypes)
    final_rows, rank_order, reconcile_summary = _finalize_ranked_rows(prelim_rows, observations_path)

    resident_memory = final_stage.memory_receipt if final_stage is not None and final_stage.step_eval is eff_eval else None
    bundle = _assemble_export_bundle(
        parsed=parsed, eff_case=eff_case, step_req=step_req, step_eval=eff_eval,
        seq_count=seq_count, cluster_conc=cluster_conc,
        graph_id=eff_eval.graph_id, pipelines=eff_eval.pipelines, final_rows=final_rows,
        demands_ns=demands_ns, rank_order=rank_order, reconcile_summary=reconcile_summary,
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
        resident_memory=resident_memory,
    )
    return OriginReceipt(
        _evaluation_receipt(bundle, unfolded_rows, eff_eval, eff_case, final_stage),
        bundle, resident_memory, _occurrence_work(unfolded_rows, eff_eval),
    )


def _build_checkpoint_and_va_summary(
    parsed: Case,
    mem_ledger: MemoryCalculatorLedger,
    scen: Mapping[str, Any],
    seq_count: int,
    *,
    va_serving_rules_summary: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    del mem_ledger, scen, seq_count
    hw_fam = normalize_hw_family(str(parsed.machine.sku or parsed.machine.name or resolve_arch_family_tag(parsed)))
    ckpt = resolve_default_checkpoint(str(parsed.model.name), hw_family=hw_fam)
    ckpt_summary = (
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
    scen: Mapping[str, Any],
    weight_quant: str | None,
    cache_dtype: str | None,
    engram_host_offload: bool | None,
    include_vision_tower: bool | None,
    apply_preset_to_ignored: bool,
    handoff_tpot_ms: float | None,
    resident_memory: ResidentMemoryReceipt | None,
) -> tuple[Any, float, float, str, Any]:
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
    asym_batch: tuple[int, ...] = ()
    if not step_req.requests and not isinstance(step_req.sequences, int):
        dp_n = max(1, int(parsed.runtime.parallel.dp))
        counts = cohort_sequence_counts(step_req.sequences, range(dp_n))
        cand_batch = tuple(int(counts[r]) for r in range(dp_n))
        if len(set(cand_batch)) > 1:
            asym_batch = cand_batch
    if resident_memory is not None:
        mem_ledger = compute_memory_quant_ledger(
            parsed, phase=step_req.phase, seq_len=ledger_seq_len, concurrency=ledger_conc,
            memory_receipt=resident_memory, weight_quant=weight_quant, cache_dtype=cache_dtype,
            engram_host_offload=engram_host_offload, include_vision_tower=include_vision_tower,
            apply_preset_to_ignored=apply_preset_to_ignored,
        )
    elif step_req.requests or asym_batch:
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
                batch_per_dp=asym_batch,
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
    meta_dict = dict(parsed.runtime.metadata)
    eff_handoff = (
        max(0.0, float(handoff_tpot_ms if handoff_tpot_ms is not None else (meta_dict.get("handoff_tpot_ms", 0.0) or 0.0)))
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
    metadata = dict(parsed.runtime.metadata)
    if metadata.get("captured_execution_mode") == "FULL_DECODE_ONLY":
        return "full_decode_only"
    explicit = str(parsed.runtime.graph_capture_mode or "").strip()
    if explicit:
        return explicit
    meta = dict(parsed.runtime.metadata)
    comp = meta.get("compilation_config")
    if isinstance(comp, Mapping):
        cg_mode = str(comp.get("cudagraph_mode") or comp.get("mode") or "").strip()
        if cg_mode:
            return cg_mode
    return "none"


def _build_effective_config_dict(
    parsed: Case,
    mem_ledger: MemoryCalculatorLedger,
    scen: Mapping[str, Any],
    *,
    graph_capture_mode: str,
    track_name: str,
    stream_core_budget_summary: str,
    moe_route_summary: Mapping[str, Any],
    serve_script_supplied: bool,
) -> dict[str, Any]:
    p = parsed.runtime.parallel
    meta = dict(parsed.runtime.metadata)
    add_cfg = meta.get("additional_config") if isinstance(meta.get("additional_config"), Mapping) else {}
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
        "feature_track_report": deepcopy(meta.get("feature_track_report") or {}),
        "weight_quant": str(mem_ledger.weight_quant or ""),
        "cache_dtype": str(mem_ledger.cache_dtype or ""),
        "spec_method": str(scen.get("spec_method", "None")),
        "spec_proposals": int(scen.get("spec_proposals", 0) or 0),
        "multistream_overlap_shared_expert": bool(
            moe_route_summary.get("multistream_overlap_shared_expert")
            if moe_route_summary
            else (
                meta.get("multistream_overlap_shared_expert", False)
                or bool(parsed.runtime.multistream_overlap_shared_expert)
            )
        ),
        "enable_fused_mc2": (
            int(moe_route_summary.get("enable_fused_mc2", 0) or 0)
            if moe_route_summary
            else int(add_cfg.get("enable_fused_mc2", 0) or 0)
        ),
        "moe_route": dict(moe_route_summary) if moe_route_summary else {},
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
    parsed: Case, p0: Mapping[str, Any],
) -> tuple[dict[str, float], str]:
    default_dt = str(p0.get("default_dtype") or "").strip()
    hw_peaks_summary = {
        "cube_peak_flops_per_s": _die_cube_peak_rate(p0["die"], default_dt, default_dt),
        "vector_peak_ops_per_s": float(p0["vector_peak_ops_per_s"]),
        "hbm_peak_bytes_per_s": float(p0["hbm_peak_bytes_per_s"]),
        "mte2_peak_bytes_per_s": float(p0.get("mte2_peak_bytes_per_s") or p0["hbm_peak_bytes_per_s"]),
        "mte3_peak_bytes_per_s": float(p0.get("mte3_peak_bytes_per_s") or p0["hbm_peak_bytes_per_s"]),
        "fixpipe_peak_bytes_per_s": float(p0.get("fixpipe_peak_bytes_per_s") or p0["hbm_peak_bytes_per_s"]),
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


def _resolve_calibrated_launch_us(parsed: Case, primitive_table: Any) -> tuple[float, float, float]:
    """Read calibrated STARS/host launch durations (us) from PrimitiveTable or runtime.submission."""
    sub = SubmissionPolicy(**parsed.runtime.submission)
    sub_kernel_us = max(0.0, float(sub.kernel_launch_ms or 0.0) * US_PER_MS)
    sub_graph_us = max(0.0, float(sub.graph_replay_ms or 0.0) * US_PER_MS)
    pt_host_us = 0.0
    pt_issue_us = 0.0
    pt_h2d_us = 0.0
    if isinstance(primitive_table, PrimitiveTable):
        host_ns = _table_band_p50(primitive_table, "P15_rts_stars", "host_submit_ns")
        issue_ns = _table_band_p50(primitive_table, "P15_rts_stars", "issue_interval_ns")
        h2d_ns = _table_band_p50(primitive_table, "P20_host_dma_sync", "pinned_dma_startup_ns")
        if host_ns is not None and host_ns > 0.0:
            pt_host_us = float(host_ns) / NS_PER_US
        if issue_ns is not None and issue_ns > 0.0:
            pt_issue_us = float(issue_ns) / NS_PER_US
        if h2d_ns is not None and h2d_ns > 0.0:
            pt_h2d_us = float(h2d_ns) / NS_PER_US
    host_launch_us = sub_kernel_us if sub_kernel_us > 0.0 else (pt_host_us if pt_host_us > 0.0 else pt_issue_us)
    graph_launch_us = sub_graph_us if sub_graph_us > 0.0 else (pt_issue_us if pt_issue_us > 0.0 else host_launch_us)
    h2d_startup_us = pt_h2d_us if pt_h2d_us > 0.0 else host_launch_us
    return host_launch_us, graph_launch_us, h2d_startup_us


def _canonical_step_request_digest_fields(step_req: StepRequest) -> dict[str, Any]:
    raw_seqs = step_req.sequences
    if isinstance(raw_seqs, Mapping):
        norm_seqs: Any = sorted((int(k), int(v)) for k, v in raw_seqs.items())
    elif isinstance(raw_seqs, (tuple, list)):
        norm_seqs = [int(v) for v in raw_seqs]
    else:
        norm_seqs = int(raw_seqs)
    norm_reqs = [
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
            int(step_req.media_tokens_per_sequence)
            if step_req.media_tokens_per_sequence is not None else None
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
    pd_pool_summary: Mapping[str, Any] | None = None,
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


def _resolve_bundle_identity_and_extras(
    parsed: Case,
    *,
    step_req: StepRequest,
    graph_id: str,
    track_name: str,
    mem_ledger: MemoryCalculatorLedger,
    scen: Mapping[str, Any],
    graph_mode: str,
    stream_core_budget_summary: str,
    moe_route_summary: Mapping[str, Any],
    serve_script_supplied: bool,
    rebound_primitive_table: Any,
    target_envelope_applied: bool,
    rewrite_plan_sha256: str,
    applied_edit_receipts: tuple[dict[str, Any], ...],
    per_layer_timings: Mapping[tuple[str, int], Mapping[str, Any]],
    co_design_opportunities: tuple[Any, ...],
    stage_waterfall: tuple[dict[str, Any], ...],
    step_span_ns: int,
    idle_or_wait_ns: int,
    step_l_star_ns: int,
    engine_step_receipt: EngineStepReceipt | None,
    reverted_to_native_baseline: bool,
    handoff_tpot_ms: float = 0.0,
    deployment_total_dies: int = 0,
    pd_pool_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    eff_cfg = _build_effective_config_dict(
        parsed, mem_ledger, scen, graph_capture_mode=graph_mode, track_name=track_name,
        stream_core_budget_summary=stream_core_budget_summary,
        moe_route_summary=moe_route_summary if isinstance(moe_route_summary, Mapping) else {},
        serve_script_supplied=serve_script_supplied,
    )
    host_launch_us, graph_launch_us, h2d_startup_us = _resolve_calibrated_launch_us(
        parsed, rebound_primitive_table,
    )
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
    return _filter_dataclass_kwargs(
        _BUNDLE_FIELDS,
        {
            "applied_edit_receipts": applied_edit_receipts,
            "effective_config": eff_cfg,
            "serve_script_supplied": bool(serve_script_supplied),
            "per_layer_timings": dict(per_layer_timings) if isinstance(per_layer_timings, Mapping) else {},
            "co_design_opportunities": tuple(co_design_opportunities),
            "stage_waterfall": tuple(stage_waterfall),
            "step_span_ns": step_span_ns,
            "idle_or_wait_ns": idle_or_wait_ns,
            "step_l_star_ns": step_l_star_ns,
            "case_digest": case_digest,
            "execution_key_sha256": exec_key,
            "engine_step_receipt": engine_step_receipt,
            "reverted_to_native_baseline": bool(reverted_to_native_baseline),
            "host_launch_us": host_launch_us,
            "graph_launch_us": graph_launch_us,
            "h2d_startup_us": h2d_startup_us,
        },
    )


def _assemble_export_bundle(
    *, parsed: Case, eff_case: Case, step_req: StepRequest, step_eval: StepEvaluation | None,
    seq_count: int, cluster_conc: int, graph_id: str, pipelines: tuple[FusedPipelineDescriptor, ...],
    final_rows: tuple[OperatorExportRow, ...], demands_ns: Sequence[Mapping[str, int]],
    rank_order: Sequence[int], reconcile_summary: ReconciliationSummary | None,
    archetypes: Sequence[LayerArchetypeSpec], full_schedule: Sequence[TraceScheduleEntry],
    total_target_layers: int, total_draft_layers: int, use_archetype_dedup: bool,
    target_envelope_applied: bool, peaks_by_stage: Mapping[int, dict[str, Any]],
    weight_quant: str | None, cache_dtype: str | None, engram_host_offload: bool | None,
    include_vision_tower: bool | None, apply_preset_to_ignored: bool, top_k_radar: int,
    audit_triggers: tuple[Any, ...] = (),
    rewrite_plan_sha256: str = "", rewrite_verification_passed: bool = False,
    allow_unbound_formula: bool = True,
    handoff_tpot_ms: float | None = None,
    deployment_total_dies: int | None = None,
    pd_pool_summary: Mapping[str, Any] | None = None,
    rebound_primitive_table: Any = None,
    applied_edit_receipts: tuple[dict[str, Any], ...] = (),
    stream_core_budget_summary: str = "",
    moe_route_summary: Mapping[str, Any] = (),
    serve_script_supplied: bool = False,
    per_layer_timings: Mapping[tuple[str, int], Mapping[str, Any]] = (),
    co_design_opportunities: tuple[Any, ...] = (),
    stage_waterfall: tuple[dict[str, Any], ...] = (),
    unfolded_step_span_ns: int = 0,
    unfolded_idle_ns: int = 0,
    unfolded_l_star_ns: int = 0,
    unfolded_cert_valid: bool = True,
    unfolded_tight_res: tuple[str, ...] = (),
    engine_step_receipt: EngineStepReceipt | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    reverted_to_native_baseline: bool = False,
    va_serving_rules_summary: Mapping[str, Any] | None = None,
    resident_memory: ResidentMemoryReceipt | None = None,
) -> ExportBundle:
    """[Cohesive-Pipeline] Materialize step accounting, scenario identity and historical report values."""
    del demands_ns, unfolded_idle_ns
    (
        step_span_ns, idle_or_wait_ns, step_span_us, op_sum_us,
        step_l_star_ns, step_l_star_us, cert_valid,
    ) = _resolve_bundle_step_accounting(
        final_rows, step_eval=step_eval, unfolded_step_span_ns=unfolded_step_span_ns,
        unfolded_l_star_ns=unfolded_l_star_ns, unfolded_cert_valid=unfolded_cert_valid,
    )
    tight_res = tuple(unfolded_tight_res)
    p0 = peaks_by_stage.get(0) or _die_peaks_for_stage(eff_case, 0, 0)
    active_stages = max(1, len(peaks_by_stage))
    cube_mfu, vec_mfu, hbm_mbu, link_util, net_roof, exposed_us, b_mix = _compute_network_efficiency_summary(
        final_rows, step_span_us, p0, active_stage_count=active_stages, peaks_by_stage=peaks_by_stage,
    )
    gap_radar = _build_bundle_gap_radar(
        final_rows, rank_order, step_span_us=step_span_us, top_k_radar=top_k_radar,
    )
    scen = _extract_scenario_meta(parsed, step_req, final_rows)
    hw_peaks_summary, die_summary = _build_hw_peaks_and_die_summary(parsed, p0)
    mem_ledger, eff_handoff, sla_slack, sla_regime, macro_wall = _build_bundle_memory_and_sla(
        parsed, step_req=step_req, seq_count=seq_count, step_span_us=step_span_us,
        scen=scen, weight_quant=weight_quant, cache_dtype=cache_dtype,
        engram_host_offload=engram_host_offload, include_vision_tower=include_vision_tower,
        apply_preset_to_ignored=apply_preset_to_ignored, handoff_tpot_ms=handoff_tpot_ms,
        resident_memory=resident_memory,
    )
    step_s = max(step_span_us / US_PER_SECOND, MIN_POSITIVE_SECONDS)
    eff_cluster_conc = max(0, int(cluster_conc))
    avg_tok = max(0.0, float(scen["avg_accepted_tokens"]))
    tps = float(eff_cluster_conc) * avg_tok / step_s
    num_dies = max(1, int(mem_ledger.total_dies or len(parsed.machine.dies)))
    n_tok_per_die = float(eff_cluster_conc) * avg_tok / float(num_dies)
    us_per_tok_die = (step_span_us / n_tok_per_die) if n_tok_per_die > MIN_DENOM_EPS else 0.0
    meta_dict = dict(parsed.runtime.metadata)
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
    raw_pd_pool = pd_pool_summary if pd_pool_summary is not None else meta_dict.get("pd_pool_summary")
    eff_pd_pool = dict(raw_pd_pool) if isinstance(raw_pd_pool, Mapping) else None
    if eff_pd_pool:
        scen["deployment_mode"] = DEPLOYMENT_MODE_LABELS["pd_disaggregated"]
    raw_dep_dies = (
        deployment_total_dies if deployment_total_dies is not None
        else (eff_pd_pool.get("used_dies") if eff_pd_pool else meta_dict.get("deployment_total_dies"))
    )
    eff_dep_dies = max(0, int(raw_dep_dies or 0))
    graph_mode = _resolve_graph_capture_mode(parsed)
    bundle_extras = _resolve_bundle_identity_and_extras(
        parsed,
        step_req=step_req, graph_id=graph_id, track_name=track_name,
        mem_ledger=mem_ledger, scen=scen, graph_mode=graph_mode,
        stream_core_budget_summary=stream_core_budget_summary,
        moe_route_summary=moe_route_summary, serve_script_supplied=serve_script_supplied,
        rebound_primitive_table=rebound_primitive_table,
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
    return ExportBundle(
        schema=EXPORT_BUNDLE_SCHEMA, model_name=str(parsed.model.name),
        hardware_sku=str(parsed.machine.sku or parsed.machine.name),
        phase=step_req.phase, scope=step_req.scope, graph_id=graph_id,
        tokens_per_seq=int(step_req.tokens), context_tokens=int(step_req.context), sequences=seq_count,
        step_span_us=step_span_us, operator_sum_us=op_sum_us,
        step_l_star_lean_us=step_l_star_us, step_certificate_valid=cert_valid,
        step_tight_resources=tight_res,
        throughput_tokens_per_s=tps, throughput_per_die_tokens_per_s=tps / float(num_dies),
        network_cube_mfu=cube_mfu, network_vec_mfu=vec_mfu,
        network_mbu=hbm_mbu, network_link_util=link_util, network_roofline_efficiency=net_roof,
        exposed_breakdown_us=exposed_us, bottleneck_mix=b_mix, hardware_peaks=hw_peaks_summary,
        operators=final_rows, pipelines=pipelines, gap_radar=gap_radar,
        memory_ledger=mem_ledger, reconciliation=reconcile_summary,
        archetypes=tuple(a for a in archetypes if a.archetype_id in active_ids),
        full_trace_schedule=filtered_schedule,
        total_target_layers=total_target_layers, total_draft_layers=total_draft_layers,
        graph_capture_mode=graph_mode,
        feature_track=track_name, hardware_die_summary=die_summary,
        target_envelope_applied=target_envelope_applied,
        n_tok_per_die=n_tok_per_die, us_per_tok_die=us_per_tok_die,
        sla_regime=sla_regime, sla_slack_ms=sla_slack,
        semantic_audit_triggers=audit_triggers,
        macro_wall_trigger=macro_wall, rewrite_plan_sha256=rewrite_plan_sha256,
        rewrite_verification_passed=rewrite_verification_passed,
        recommended_checkpoint=ckpt_summary, va_serving_rules_summary=va_summary,
        analysis_mode=bundle_mode, binding_state=bundle_binding,
        has_unbound_formula_ops=has_unbound, handoff_tpot_ms=eff_handoff,
        cluster_concurrency=eff_cluster_conc, deployment_total_dies=eff_dep_dies,
        pd_pool_summary=eff_pd_pool, calibration_basis=None,
        dual_track_bounds=dual_track_bounds,
        **scen, **bundle_extras,
    )
