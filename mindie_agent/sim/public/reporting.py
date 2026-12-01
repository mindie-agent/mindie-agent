# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Evaluation-to-export L5b orchestrator outside pure read-only ``mindie_sim.export``.

[Role] Bridge ``PredictionSpine``, ``compose.runtime.resolve_step_contracts``,
  ``optimization.ladder.solve_target_step_receipt``, ``optimization.codesign``,
  ``rewrite.schema.load_rewrite_plan``, and ``stacks.vllm_ascend.speculative``
  into pure read-only ``mindie_sim.export`` views (``ExportBundle``,
  ``OperatorMatrixManifest``, ``BenchPlanV2``) so ``mindie_sim/export/**``
  remains syntactically isolated (``AG018``) from lowering and optimization.
[Invariants]
  * Every bundle and matrix cell executes through the single ``PredictionSpine``
    with resolved ``(ScenarioContract, RuntimeQuantPlan, StackLoweringPlan)``
    contracts; zero duplicate evaluators or re-lowering paths.
  * Never imports ``mindie_sim.api``, ``mindie_sim.solve``, or ``mindie_sim.cli``
    so the L5b call graph stays strictly acyclic.
[Timeouts & Locks] Honors ``ReplayOptions.deadline_mono``; no locks or device
  contexts.
[Side-Effect Policy] Read-only over caller cases and observation paths; delegates
  explicit output writes to ``export.matrix_writer`` only when requested.
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE
from mindie_agent.sim.catalog.npu_checkpoints import normalize_hw_family
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.export.bundle import (
    project_bundle,
    project_feature_track_report,
    resolve_hardware_alias,
)
from mindie_agent.sim.export.matrix_projection import (
    DEFAULT_HISPARSE_TOPK_BUFFER,
    DEFAULT_OUTPUT_TOKENS_BUDGET,
    DEFAULT_PREFILL_CHUNK_CAP,
    DEFAULT_TP,
    FABRIC_ROUTE_LINK_TIERS,
    MIN_POSITIVE_DENOM,
    ROUND_PCT_DIGITS,
    ROUND_US_DIGITS,
    _fabric_v2_cases_for_sku,
    _hardware_machine_direct,
    _resolve_local_kv_abi_divisor,
    _resolve_model_label,
    _short_digest,
    build_fabric_cases,
    build_hardware_view,
    derive_physical_seq_cliffs,
    finalize_operator_matrix_manifest,
    project_matrix_cell,
    render_subgraph_plan_v1_compat,
    resolve_model_spec_public,
)
from mindie_agent.sim.export.matrix_projection import (
    build_bench_plan as _build_bench_plan_pure,
)
from mindie_agent.sim.export.matrix_projection import (
    build_bench_plans_by_sku as _build_bench_plans_by_sku_pure,
)
from mindie_agent.sim.export.matrix_projection import (
    enumerate_parallel_arms as _enumerate_parallel_arms_pure,
)
from mindie_agent.sim.export.matrix_writer import (
    MatrixExportProjection,
    MatrixExportReceipt,
    prepare_operator_matrix,
)
from mindie_agent.sim.export.matrix_writer import (
    export_operator_matrix as _export_operator_matrix_pure,
)
from mindie_agent.sim.export.trace_exporter import export_msprof_trace as _export_msprof_trace_pure
from mindie_agent.sim.export.xlsx_exporter import XlsxExportSummary, prepare_comparison_xlsx
from mindie_agent.sim.export.xlsx_exporter import (
    export_comparison_xlsx as _export_comparison_xlsx_pure,
)
from mindie_agent.sim.observations.campaign_reconcile import (
    enrich_operator_matrix,
    reconcile_campaign,
    verify_campaign_integrity,
)
from mindie_agent.sim.optimization.codesign import collect_codesign_opportunities
from mindie_agent.sim.optimization.ladder import solve_target_step_receipt
from mindie_agent.sim.prediction.collectives.protocol import (
    lower_collective,
    submit_lowered_collective,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.collectives.topology import Topology as MatrixCaseTopology
from mindie_agent.sim.prediction.evaluation import EvaluationContext
from mindie_agent.sim.prediction.execution.dispatch import cohorts
from mindie_agent.sim.prediction.memory_accounting import evaluate_hbm_admissibility
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.network.sla import _cohort_hw_signature
from mindie_agent.sim.prediction.operator_analysis import cohort_sequence_counts
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.spine import default_spine, propagate_receipt_dual_track_bounds
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.origin import (
    _applied_pipeline_receipts,
    _resolve_case_stack_track,
    _select_final_receipt_stage,
    finalize_evaluation,
)
from mindie_agent.sim.reporting import (
    build_dual_track_bounds_payload,
    prepare_blind_plan,
    prepare_trace,
    resolve_dual_track_bounds,
)
from mindie_agent.sim.rewrite.schema import FuseRegion, RewritePlan, load_rewrite_plan
from mindie_agent.sim.schema.bench_matrix import (
    BYTES_PER_GB,
    DEFAULT_SEQ_MIN,
    PCT_SCALE,
    US_PER_SECOND,
    BenchPlanV2,
    CampaignManifest,
    CanonicalKernelKey,
    HardwareNominalSpec,
    HbmAdmissibilityReceipt,
    MatrixSpec,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    ParallelArmSpec,
    PhaseKind,
    ReverseIndexEntry,
    SeqCliffPoint,
    StepSummary,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.report import (
    DEFAULT_EXPORT_TARGET_TRIALS,
    DEFAULT_GAP_RADAR_TOP_K,
    MIB_BYTES,
    US_PER_MS,
    ComparisonRequest,
    ExportBundle,
    FabricOperatorCurvePoint,
    OriginReceipt,
    TraceExportSummary,
    TraceProjection,
    XlsxProjection,
)
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary
from mindie_agent.sim.schema.stack import StackTrackSpec
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    CaseInput,
    EngineStepReceipt,
    LoweringRequest,
    ReplayOptions,
    StepEvaluation,
    StepRequest,
    resolve_arch_family_tag,
)
from mindie_agent.sim.stacks.vllm_ascend.speculative import build_va_serving_rules
from mindie_agent.sim.sweep.pd import _prefill_prefix_split

_DEFAULT_REPLAY = ReplayOptions()
MAX_CAMPAIGN_JSON_BYTES = 50 * MIB_BYTES

_FABRIC_PROTOCOL_COLLECTIVES: Mapping[str, str] = {
    "all_reduce": "allreduce",
    "all_gather": "allgather",
    "reduce_scatter": "reduce_scatter",
    "all_to_all": "alltoall",
    "all_to_all_v": "alltoallv",
}


def _structure_maps_from_payload(
    payload: Mapping[str, Any] | None,
) -> tuple[dict[tuple[int, int, str], dict[str, Any]], dict[tuple[int, int, str], dict[str, Any]]]:
    if not isinstance(payload, Mapping):
        return {}, {}
    native_by_node: dict[str, dict[str, Any]] = {}
    for call in payload.get("native_calls") or ():
        if isinstance(call, Mapping) and call.get("node_id"):
            native_by_node[str(call["node_id"])] = dict(call)
    node_by_occ: dict[tuple[int, int, str], dict[str, Any]] = {}
    occ_by_nid: dict[str, tuple[int, int, str]] = {}
    for node in (*(payload.get("nodes") or ()), *(payload.get("resource_operators") or ())):
        if isinstance(node, Mapping) and node.get("op_id"):
            nd = dict(node)
            nid = str(nd.get("node_id") or "")
            if nid and nid in native_by_node:
                nd["native_call"] = native_by_node[nid]
            occ_key = (int(nd.get("replica", 0) or 0), int(nd.get("stage", 0) or 0), str(nd["op_id"]))
            node_by_occ[occ_key] = nd
            if nid:
                occ_by_nid[nid] = occ_key
    subgraph_by_occ: dict[tuple[int, int, str], dict[str, Any]] = {}
    for sg in payload.get("subgraphs") or ():
        if not isinstance(sg, Mapping):
            continue
        sg_dict = dict(sg)
        for nid in sg_dict.get("node_ids") or ():
            occ_key = occ_by_nid.get(str(nid))
            if occ_key is not None:
                subgraph_by_occ.setdefault(occ_key, sg_dict)
    return node_by_occ, subgraph_by_occ


def _remap_link_ranks(lk: Any, rank_swap: Mapping[int, int]) -> Any:
    new_members = tuple(rank_swap.get(int(m), int(m)) for m in lk.members)
    new_rates = tuple((rank_swap.get(r, r), rate) for r, rate in lk.endpoint_rates)
    new_ids = tuple((rank_swap.get(r, r), eid) for r, eid in lk.endpoint_ids)
    return replace(lk, members=new_members, endpoint_rates=new_rates, endpoint_ids=new_ids)


def _cohort_case_for_group(parsed: Case, group: tuple[int, ...], base_group: tuple[int, ...]) -> Case:
    if group == base_group or len(group) != len(base_group):
        return parsed
    p = parsed.runtime.parallel
    stride = max(1, int(p.pp)) * max(1, int(p.tp) * int(p.pcp))
    src_idx = [r * stride + k for r in group for k in range(stride)]
    dst_idx = [r * stride + k for r in base_group for k in range(stride)]
    dies = list(parsed.machine.dies)
    if max(src_idx, default=-1) >= len(dies) or max(dst_idx, default=-1) >= len(dies):
        return parsed
    rank_swap: dict[int, int] = {}
    for d_i, s_i in zip(dst_idx, src_idx, strict=False):
        d_rank, s_rank = int(dies[d_i].rank), int(dies[s_i].rank)
        rank_swap[s_rank] = d_rank
        rank_swap[d_rank] = s_rank
        dies[d_i], dies[s_i] = replace(dies[s_i], rank=d_rank), replace(dies[d_i], rank=s_rank)
    new_links = tuple(_remap_link_ranks(lk, rank_swap) for lk in parsed.machine.links)
    return replace(
        parsed,
        machine=replace(parsed.machine, dies=tuple(dies), links=new_links),
    )


def _distinct_cohort_workloads(
    parsed: Case, step_req: StepRequest,
) -> tuple[tuple[tuple[int, ...], Case, StepRequest], ...]:
    groups = [tuple(int(r) for r in grp) for grp in cohorts(parsed.runtime.parallel, parsed.machine)]
    if len(groups) <= 1:
        return ()
    hw0 = _cohort_hw_signature(parsed, groups[0])
    if step_req.requests:
        seen_hw: list[Any] = []
        req_slices: list[tuple[tuple[int, ...], Case, StepRequest]] = []
        for grp in groups:
            hw_sig = _cohort_hw_signature(parsed, grp)
            if any(hw_sig == prev for prev in seen_hw):
                continue
            seen_hw.append(hw_sig)
            c_case = parsed if hw_sig == hw0 else _cohort_case_for_group(parsed, grp, groups[0])
            req_slices.append((grp, c_case, step_req))
        return tuple(req_slices) if len(req_slices) > 1 else ()
    dp = max(1, int(parsed.runtime.parallel.dp))
    if isinstance(step_req.sequences, int):
        per_rep = [int(step_req.sequences)] * dp
    else:
        counts = cohort_sequence_counts(step_req.sequences, range(dp))
        per_rep = [int(counts[r]) for r in range(dp)]
    seen: list[tuple[Any, tuple[int, ...]]] = []
    slices: list[tuple[tuple[int, ...], Case, StepRequest]] = []
    for grp in groups:
        g_seqs = tuple(per_rep[r] for r in grp)
        if not any(v > 0 for v in g_seqs):
            continue
        hw_sig = _cohort_hw_signature(parsed, grp)
        sig_key = (hw_sig, g_seqs)
        if any(sig_key == prev for prev in seen):
            continue
        seen.append(sig_key)
        c_case = parsed if hw_sig == hw0 else _cohort_case_for_group(parsed, grp, groups[0])
        c_req = replace(step_req, sequences=(g_seqs[0] if len(g_seqs) == 1 else g_seqs))
        slices.append((grp, c_case, c_req))
    if len(slices) <= 1 and (not slices or (slices[0][0] == groups[0] and slices[0][1] is parsed)):
        return ()
    return tuple(slices)


def _evaluate_step_via_spine(
    eval_case: Case,
    step_req: StepRequest,
    *,
    replay: ReplayOptions,
    primitive_table: Any,
    streams: tuple[Any, ...],
) -> tuple[
    StepEvaluation,
    dict[tuple[int, int, str], dict[str, Any]],
    dict[tuple[int, int, str], dict[str, Any]],
    StackTrackSpec | None,
]:
    spine = default_spine()
    sc, qp, lp = resolve_step_contracts(eval_case, step_req)
    prepared = spine.lower(
        eval_case,
        LoweringRequest(step=step_req),
        scenario_contract=sc,
        runtime_quant_plan=qp,
        stack_lowering_plan=lp,
        streams=streams,
    )
    step_eval = spine.run_step(
        prepared, replay, primitive_table=primitive_table, scenario_contract=sc,
    )
    struct_by_occ, subgraph_by_occ = _structure_maps_from_payload(prepared.structure_payload)
    return step_eval, struct_by_occ, subgraph_by_occ, lp.track_spec


def _compute_va_serving_rules_summary(
    parsed: Case,
    *,
    step_req: StepRequest,
    cache_dtype: str | None,
) -> dict[str, Any]:
    hw_fam = normalize_hw_family(str(parsed.machine.sku or parsed.machine.name or resolve_arch_family_tag(parsed)))
    meta = dict(parsed.runtime.metadata)
    spec_tokens = int(meta.get("draft_proposal_tokens", 0) or 0)
    inferred = max(0, int(step_req.tokens) - 1) if step_req.phase == "decode" else 0
    proposals = spec_tokens if spec_tokens > 0 else inferred
    p = parsed.runtime.parallel
    seq_count = int(step_req.sequences) if isinstance(step_req.sequences, int) else max(
        (int(v) for v in step_req.sequences), default=1,
    )
    if step_req.requests:
        seq_count = max(1, sum(1 for v in step_req.requests if not v.padding))
    eff_kv = str(cache_dtype or "bf16").strip().lower()
    va_rules = build_va_serving_rules(
        str(parsed.model.name),
        hw_family=hw_fam,
        tp=int(p.tp), dp=int(p.dp), ep=int(p.ep), pp=int(p.pp),
        target_kv_dtype=eff_kv,
        enable_speculative=(proposals > 0),
        num_speculative_tokens=(proposals if proposals > 0 else None),
        max_num_seqs=max(1, seq_count),
    )
    return {
        "effective_kv_cache_dtype": va_rules.effective_kv_cache_dtype,
        "speculative_enabled": va_rules.speculative_enabled,
        "speculative_method": va_rules.resolved_speculative.method if va_rules.resolved_speculative else "",
        "draft_model": va_rules.resolved_speculative.draft_model if va_rules.resolved_speculative else "",
        "draft_tp": va_rules.resolved_speculative.draft_tensor_parallel_size if va_rules.resolved_speculative else None,
        "capture_sizes": list(va_rules.compilation_config.get("cudagraph_capture_sizes") or ()),
        "hw_isa_guidance": va_rules.hw_isa_guidance,
    }


def _project_verified_edits(plan: RewritePlan | None) -> tuple[dict[str, Any], ...]:
    """Render caller edit evidence once the target step has verified the plan."""
    if plan is None:
        return ()
    receipts = []
    for edit in plan.edits:
        operation = edit.operation
        record = {
            "edit_id": edit.edit_id,
            "opcode": type(operation).__name__,
            "status": "applied",
            "verified": True,
        }
        if isinstance(operation, FuseRegion):
            record.update(
                members=[member.id for member in operation.members],
                fusion_tier=str(operation.fusion_tier),
                abi_ids=[boundary.abi_id for boundary in operation.kernel_boundaries if boundary.abi_id],
            )
        receipts.append(record)
    return tuple(receipts)


def _run_target_receipt_for_case(
    eval_case: Case,
    step_req: StepRequest,
    *,
    replay: ReplayOptions,
    primitive_table: Any,
    ext_plan: Any,
    target_max_trials: int,
    allow_unbound_formula: bool,
    five_level_report: Any = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    include_dual_track_bounds: bool = False,
    t_obs_ns: int | None = None,
) -> tuple[EngineStepReceipt, tuple[Any, ...], tuple[dict[str, Any], ...], bool, str, bool]:
    rebound_pt = (
        False if primitive_table is False
        else (
            primitive_table
            if primitive_table is not None
            else EvaluationContext.create(eval_case, None, None, primitive_table=None).bindings.primitive_table
        )
    )
    pt_arg = None if rebound_pt is False else rebound_pt
    receipt = solve_target_step_receipt(
        eval_case,
        step_req,
        spine=None,
        replay=replay,
        primitive_table=pt_arg,
        stack_track="target",
        comparison_policy="monotonic_optimization",
        rewrite_plan=ext_plan,
        max_trials=max(1, int(target_max_trials)),
        allow_unbound_formula=bool(allow_unbound_formula),
    )
    eff_ladder = five_level_report
    if (
        dual_track_bounds is None
        and eff_ladder is None
        and receipt.dual_track_bounds is None
        and include_dual_track_bounds
        and pt_arg is not None
    ):
        sc, qp, lp = resolve_step_contracts(eval_case, step_req)
        eff_ladder = default_spine().optimize_ladder(
            eval_case,
            step_req,
            replay=replay,
            primitive_table=pt_arg,
            stack_id=sc.stack_id,
            scenario_contract=sc,
            runtime_quant_plan=qp,
            stack_lowering_plan=lp,
            max_trials=max(1, int(target_max_trials)),
            allow_unbound_formula=bool(allow_unbound_formula),
        )
    receipt = propagate_receipt_dual_track_bounds(
        receipt,
        dual_track_bounds=dual_track_bounds,
        ladder_report=eff_ladder,
        t_obs_ns=t_obs_ns,
    )
    _stage0, final_stage, reverted = _select_final_receipt_stage(receipt)
    plan_digest = str(final_stage.plan_sha256 or "")
    plan_verified = bool(final_stage.status == "committed" and final_stage.l_star_valid)
    if final_stage.step_eval is None:
        raise ModelingError(f"target_stage_missing_step_eval:{final_stage.stage_id}")
    if not isinstance(final_stage.step_eval.effective_case, Case):
        raise ModelingError(f"target_stage_missing_effective_case:{final_stage.stage_id}")
    applied_receipts = (
        _applied_pipeline_receipts(
            final_stage.step_eval.pipelines,
            applied_edits=_project_verified_edits(None if reverted else ext_plan),
        )
        if plan_verified else ()
    )
    out_case = final_stage.step_eval.effective_case
    co_opps = collect_codesign_opportunities(
        out_case,
        step_request=step_req,
        step_receipt=receipt,
        primitive_table=pt_arg,
    )
    return receipt, co_opps, applied_receipts, reverted, plan_digest, plan_verified


def evaluate_origin(
    case: CaseInput,
    *,
    request: StepRequest | None = None,
    step_eval: StepEvaluation | None = None,
    engine_step_receipt: EngineStepReceipt | None = None,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    observations_path: str | Path | None = None,
    weight_quant: str | None = None,
    cache_dtype: str | None = None,
    engram_host_offload: bool | None = None,
    include_vision_tower: bool | None = None,
    apply_preset_to_ignored: bool = False,
    apply_target_envelope: bool | None = None,
    target_max_trials: int = DEFAULT_EXPORT_TARGET_TRIALS,
    rewrite_plan: Any = None,
    allow_unbound_formula: bool = True,
    top_k_radar: int = DEFAULT_GAP_RADAR_TOP_K,
    primitive_table: Any = None,
    streams: tuple[Any, ...] = (),
    handoff_tpot_ms: float | None = None,
    deployment_total_dies: int | None = None,
    pd_pool_summary: Mapping[str, Any] | None = None,
    serve_script_supplied: bool = False,
    five_level_report: Any = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    include_dual_track_bounds: bool = False,
    t_obs_ns: int | None = None,
) -> OriginReceipt:
    """[Cohesive-Pipeline] Evaluate through the spine, then finalize the reporting receipt."""
    parsed = case if isinstance(case, Case) else parse_case(dict(case))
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
    if rewrite_plan is not None and apply_target_envelope is False:
        raise ModelingError("rewrite_plan_conflicts_with_apply_target_envelope_false")
    ext_plan = load_rewrite_plan(rewrite_plan) if rewrite_plan is not None else None
    has_explicit_edits = ext_plan is not None and bool(ext_plan.edits)
    track_name = _resolve_case_stack_track(parsed)
    should_synthesize = True if rewrite_plan is not None else (
        apply_target_envelope if apply_target_envelope is not None
        else (track_name == "target" and step_eval is None and engine_step_receipt is None)
    )
    caller_supplied_eval = step_eval is not None or engine_step_receipt is not None
    cohort_workloads = () if caller_supplied_eval else _distinct_cohort_workloads(parsed, step_req)
    eff_case = parsed
    eff_req = step_req
    eff_eval = step_eval
    eff_receipt = engine_step_receipt
    struct_by_occ: dict[tuple[int, int, str], dict[str, Any]] = {}
    subgraph_by_occ: dict[tuple[int, int, str], dict[str, Any]] = {}
    co_opps: tuple[Any, ...] = ()
    applied_receipts: tuple[dict[str, Any], ...] = ()
    reverted = False
    plan_digest = ""
    plan_verified = False
    resolved_track: StackTrackSpec | None = None

    if should_synthesize and eff_receipt is None:
        if cohort_workloads:
            candidates = []
            for grp, c_case, c_req in cohort_workloads:
                c_res = _run_target_receipt_for_case(
                    c_case, c_req, replay=replay, primitive_table=primitive_table,
                    ext_plan=ext_plan, target_max_trials=target_max_trials,
                    allow_unbound_formula=allow_unbound_formula,
                    five_level_report=five_level_report,
                    dual_track_bounds=dual_track_bounds,
                    include_dual_track_bounds=include_dual_track_bounds,
                    t_obs_ns=t_obs_ns,
                )
                _, c_final, _ = _select_final_receipt_stage(c_res[0])
                candidates.append((int(c_final.span_ns), -int(grp[0]), c_case, c_req, c_res))
            _, _, eff_case, eff_req, best_res = max(candidates, key=lambda item: (item[0], item[1]))
            eff_receipt, co_opps, applied_receipts, reverted, plan_digest, plan_verified = best_res
        else:
            eff_receipt, co_opps, applied_receipts, reverted, plan_digest, plan_verified = (
                _run_target_receipt_for_case(
                    parsed, step_req, replay=replay, primitive_table=primitive_table,
                    ext_plan=ext_plan, target_max_trials=target_max_trials,
                    allow_unbound_formula=allow_unbound_formula,
                    five_level_report=five_level_report,
                    dual_track_bounds=dual_track_bounds,
                    include_dual_track_bounds=include_dual_track_bounds,
                    t_obs_ns=t_obs_ns,
                )
            )
        _, final_stage, _ = _select_final_receipt_stage(eff_receipt)
        eff_eval = final_stage.step_eval
        if eff_eval is None:
            raise ModelingError(f"target_stage_missing_step_eval:{final_stage.stage_id}")
        eff_req = eff_eval.request
    if eff_eval is None and eff_receipt is None:
        if cohort_workloads:
            best_eval_item = None
            for grp, c_case, c_req in cohort_workloads:
                c_eval, c_struct, c_sub, c_track = _evaluate_step_via_spine(
                    c_case, c_req, replay=replay, primitive_table=primitive_table, streams=streams,
                )
                key = (int(round(float(c_eval.span_ms) * NS_PER_MS)), -int(grp[0]))
                if best_eval_item is None or key > best_eval_item[0]:
                    best_eval_item = (key, c_case, c_req, c_eval, c_struct, c_sub, c_track)
            assert best_eval_item is not None
            _, eff_case, eff_req, eff_eval, struct_by_occ, subgraph_by_occ, resolved_track = best_eval_item
        else:
            eff_eval, struct_by_occ, subgraph_by_occ, resolved_track = _evaluate_step_via_spine(
                parsed, step_req, replay=replay, primitive_table=primitive_table, streams=streams,
            )

    eff_dual_track = resolve_dual_track_bounds(
        five_level_report=five_level_report,
        dual_track_bounds=dual_track_bounds,
        engine_step_receipt=eff_receipt,
        t_obs_ns=t_obs_ns,
    )
    if eff_dual_track is None and include_dual_track_bounds and primitive_table is not False:
        eff_pt = (
            primitive_table
            if primitive_table is not None
            else eff_eval.primitive_table
        )
        if eff_pt is None:
            eff_pt = EvaluationContext.create(eff_case, None, None, primitive_table=None).bindings.primitive_table
        sc, qp, lp = resolve_step_contracts(eff_case, eff_req)
        eff_ladder = default_spine().optimize_ladder(
            eff_case,
            eff_req,
            replay=replay,
            primitive_table=eff_pt,
            stack_id=sc.stack_id,
            scenario_contract=sc,
            runtime_quant_plan=qp,
            stack_lowering_plan=lp,
            max_trials=max(1, int(target_max_trials)),
            allow_unbound_formula=bool(allow_unbound_formula),
        )
        eff_dual_track = resolve_dual_track_bounds(
            five_level_report=eff_ladder,
            t_obs_ns=t_obs_ns,
        )
    if eff_receipt is not None and eff_dual_track is not None:
        eff_receipt = propagate_receipt_dual_track_bounds(
            eff_receipt, dual_track_bounds=eff_dual_track,
        )

    va_summary = (
        _compute_va_serving_rules_summary(eff_case, step_req=eff_req, cache_dtype=cache_dtype)
        if eff_eval.stack_id == "vllm-ascend" else None
    )
    origin = finalize_evaluation(
        eff_case,
        request=eff_req,
        step_eval=eff_eval,
        engine_step_receipt=eff_receipt,
        dual_track_bounds=eff_dual_track,
        observations_path=observations_path,
        weight_quant=weight_quant,
        cache_dtype=cache_dtype,
        engram_host_offload=engram_host_offload,
        include_vision_tower=include_vision_tower,
        apply_preset_to_ignored=apply_preset_to_ignored,
        target_envelope_applied=bool(should_synthesize or eff_receipt is not None),
        rewrite_plan_sha256=plan_digest,
        rewrite_verification_passed=plan_verified,
        applied_edit_receipts=applied_receipts,
        reverted_to_native_baseline=reverted,
        allow_unbound_formula=allow_unbound_formula,
        top_k_radar=top_k_radar,
        primitive_table=primitive_table,
        handoff_tpot_ms=handoff_tpot_ms,
        deployment_total_dies=deployment_total_dies,
        pd_pool_summary=pd_pool_summary,
        serve_script_supplied=serve_script_supplied,
        co_design_opportunities=co_opps,
        va_serving_rules_summary=va_summary,
        struct_by_occ=struct_by_occ,
        subgraph_by_occ=subgraph_by_occ,
        fold_archetypes=(not caller_supplied_eval and observations_path is None and not has_explicit_edits),
    )
    if resolved_track is None:
        return origin
    config = origin.bundle.effective_config
    report = project_feature_track_report(config["feature_track_report"], resolved_track)
    bundle = replace(origin.bundle, effective_config={**config, "feature_track_report": report})
    return replace(origin, bundle=bundle)


def build_export_bundle(case: CaseInput | OriginReceipt, **kwargs: Any) -> ExportBundle:
    """Evaluate a case once or return the projection of a finalized receipt."""
    if isinstance(case, OriginReceipt):
        if kwargs:
            raise ModelingError("origin_receipt_projection_does_not_accept_evaluation_options")
        return project_bundle(case)
    return project_bundle(evaluate_origin(case, **kwargs))


def _report_bundle(source: ExportBundle | OriginReceipt) -> ExportBundle:
    return source.bundle if isinstance(source, OriginReceipt) else source


def export_msprof_trace(
    source: ExportBundle | OriginReceipt | TraceProjection | CaseInput,
    output_path: str | Path,
    *,
    request: StepRequest | None = None,
    step_eval: StepEvaluation | None = None,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    observations_path: str | Path | None = None,
    include_pipe_lanes: bool = True,
    include_counters: bool = True,
    include_overlap: bool = True,
) -> TraceExportSummary:
    """Evaluate (if given a ``Case``) and stream a 1:1 ``msprof`` ``trace_view.json``."""
    if isinstance(source, TraceProjection):
        return _export_msprof_trace_pure(source, output_path)
    if isinstance(source, OriginReceipt) and source.trace is not None and (
        include_pipe_lanes and include_counters and include_overlap
    ):
        return _export_msprof_trace_pure(source.trace, output_path)
    bundle = (
        _report_bundle(source) if isinstance(source, (ExportBundle, OriginReceipt))
        else build_export_bundle(
            source, request=request, step_eval=step_eval,
            replay=replay, observations_path=observations_path,
        )
    )
    projection = prepare_trace(
        bundle, include_pipe_lanes=include_pipe_lanes,
        include_counters=include_counters, include_overlap=include_overlap,
    )
    return _export_msprof_trace_pure(projection, output_path)


def export_comparison_xlsx(
    before_bundle: ExportBundle | OriginReceipt | XlsxProjection | CaseInput,
    output_path: str | Path,
    *,
    after_bundle: ExportBundle | OriginReceipt | CaseInput | None = None,
    comparison_request: Any = None,
    request: StepRequest | None = None,
    step_eval: StepEvaluation | None = None,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    observations_path: str | Path | None = None,
    weight_quant: str | None = None,
    cache_dtype: str | None = None,
    engram_host_offload: bool | None = None,
    include_vision_tower: bool | None = None,
    apply_preset_to_ignored: bool = False,
    agent_brief_path: str | Path | None = None,
    script_audit: Any = None,
    comparison_plan: Any = None,
) -> XlsxExportSummary:
    """Evaluate (if given ``Case`` input(s)) and render a pure read-only 4-sheet ``.xlsx``."""
    if isinstance(before_bundle, XlsxProjection):
        return _export_comparison_xlsx_pure(before_bundle, output_path, agent_brief_path=agent_brief_path)
    if isinstance(before_bundle, OriginReceipt) and before_bundle.workbook is not None and (
        after_bundle is None and comparison_request is None and comparison_plan is None and script_audit is None
    ):
        return _export_comparison_xlsx_pure(before_bundle.workbook, output_path, agent_brief_path=agent_brief_path)
    build_kw: dict[str, Any] = {
        "replay": replay,
        "weight_quant": weight_quant,
        "cache_dtype": cache_dtype,
        "engram_host_offload": engram_host_offload,
        "include_vision_tower": include_vision_tower,
        "apply_preset_to_ignored": apply_preset_to_ignored,
    }
    resolved_before = (
        _report_bundle(before_bundle) if isinstance(before_bundle, (ExportBundle, OriginReceipt))
        else build_export_bundle(
            before_bundle, request=request, step_eval=step_eval,
            observations_path=observations_path, **build_kw,
        )
    )
    resolved_after: ExportBundle | None = None
    if after_bundle is not None:
        resolved_after = (
            _report_bundle(after_bundle) if isinstance(after_bundle, (ExportBundle, OriginReceipt))
            else build_export_bundle(after_bundle, request=request, **build_kw)
        )
    artifact_names = None
    if agent_brief_path is not None:
        artifact_names = {
            "comparison_xlsx": Path(output_path).name,
            "agent_brief_json": Path(agent_brief_path).name,
        }
    projection = prepare_comparison_xlsx(
        resolved_before, after_bundle=resolved_after, comparison_request=comparison_request,
        artifact_names=artifact_names, script_audit=script_audit, comparison_plan=comparison_plan,
    )
    return _export_comparison_xlsx_pure(projection, output_path, agent_brief_path=agent_brief_path)


def _extract_sla_parallel(best: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("decode_parallel", "parallel", "prefill_parallel"):
        cand = best.get(key)
        if isinstance(cand, Mapping) and cand:
            return cand
    return best if any(k in best for k in ("tp", "dp", "ep", "pp")) else {}


def _solve_auto_sla_arm(
    model_ref: str | Mapping[str, Any],
    sku: str,
    *,
    deployment_mode: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN,
    layers: int | None = None,
    num_devices: int | None = None,
) -> tuple[ParallelArmSpec | None, str]:
    from mindie_agent.sim.sweep.pd import solve_optimal_deployment

    r_sku, topo_preset = resolve_hardware_alias(sku)
    prof = ascend_profiles().get(r_sku) or {}
    default_nd = int(
        num_devices
        or (prof.get("topology") or {}).get("ranks_per_node")
        or (prof.get("device") or {}).get("ranks_per_node")
        or DEFAULT_TP
    )
    solved = solve_optimal_deployment(
        model_ref, r_sku,
        num_devices=max(1, default_nd),
        topology_preset=topo_preset,
        prompt_tokens=max(1, int(seq_len)),
        output_tokens=DEFAULT_OUTPUT_TOKENS_BUDGET,
        ttft_sla_ms=ttft_slo_ms,
        tpot_sla_ms=tpot_slo_ms,
        deployment_mode=deployment_mode,
        layers=layers,
        allow_unconstrained_ttft=(ttft_slo_ms is None),
    )
    best = (
        solved.get("best_configuration")
        or solved.get("best_colocated")
        or solved.get("best_pd")
        or solved.get("best")
        or solved.get("recommended")
        or ((solved.get("pareto_frontier") or [None])[0])
    )
    if not isinstance(best, Mapping):
        return None, str(solved.get("limiting_constraint") or solved.get("status") or "auto_sla_infeasible")
    par = _extract_sla_parallel(best)
    if not par:
        return None, "auto_sla_missing_parallel_axes"
    dp = max(1, int(par.get("dp", 1) or 1))
    tp = max(1, int(par.get("tp", 1) or 1))
    ep = max(1, int(par.get("ep", 1) or 1))
    pp = max(1, int(par.get("pp", 1) or 1))
    dcp = max(1, int(par.get("dcp", par.get("cp", 1)) or 1))
    pcp = max(1, int(par.get("pcp", 1) or 1))
    nd = max(dp * tp * pp * pcp, int(best.get("used_dies") or default_nd))
    return ParallelArmSpec(
        arm_id=f"auto_sla_dp{dp}_tp{tp}_ep{ep}_pp{pp}",
        dp=dp, tp=tp, ep=ep, pp=pp, dcp=dcp, pcp=pcp, num_devices=nd,
        deployment_mode=deployment_mode, auto_sla=False,
    ), "ok"


def enumerate_parallel_arms(
    model: ModelSpec,
    sku: str,
    requested_arms: Sequence[ParallelArmSpec | str] = (),
    *,
    model_ref: str | Mapping[str, Any] | None = None,
    deployment_mode: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> tuple[tuple[ParallelArmSpec, ...], tuple[dict[str, Any], ...]]:
    'Expand parallel arms (solving any ``auto_sla`` requests outside ``mindie_agent.sim.export``).'
    resolved_req: list[ParallelArmSpec | str] = []
    skipped_pre: list[dict[str, Any]] = []
    for item in requested_arms:
        match item:
            case ParallelArmSpec(auto_sla=True):
                arm_id, arm_mode, num_devices = item.arm_id, item.deployment_mode, item.num_devices
            case str() if item.strip().lower() == "auto_sla":
                arm_id, arm_mode, num_devices = "auto_sla", None, None
            case _:
                resolved_req.append(item)
                continue
        solved, reason = _solve_auto_sla_arm(
            model_ref if model_ref is not None else model.to_dict(), sku,
            deployment_mode=arm_mode or deployment_mode,
            ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
            seq_len=seq_len, layers=layers,
            num_devices=num_devices,
        )
        if solved is not None:
            resolved_req.append(solved)
        else:
            skipped_pre.append({"arm_id": arm_id, "reason": reason})
    if requested_arms and not resolved_req:
        return (), tuple(skipped_pre)
    arms, skipped = _enumerate_parallel_arms_pure(
        model, sku, resolved_req,
        deployment_mode=deployment_mode, feature_track=feature_track,
    )
    return arms, (*skipped_pre, *skipped)


def _compose_cell_case(
    model_input: str | Path | Mapping[str, Any],
    sku: str,
    *,
    arm: ParallelArmSpec,
    phase: PhaseKind,
    seq_len: int,
    concurrency: int,
    spec: MatrixSpec,
    layers: int | None,
    feature_track: str,
    topology_preset_override: str | None = None,
) -> tuple[Case, StepRequest]:
    resolved_sku, alias_preset = resolve_hardware_alias(sku)
    topo_preset = topology_preset_override if topology_preset_override is not None else alias_preset
    eff_nd = arm.num_devices or (arm.dp * arm.tp * arm.pp * arm.pcp)
    quant_arg: str | None = None
    va_rec: bool | None = True if spec.quant_policy == "auto_va" else None
    if spec.quant_policy not in {"", "checkpoint", "auto_va"}:
        quant_arg = spec.quant_policy
    prompt_tok = max(1, int(seq_len))
    q_tok = 1 + max(0, int(spec.mtp_proposal_tokens))
    out_tok = q_tok if phase == "decode" else DEFAULT_OUTPUT_TOKENS_BUDGET
    raw_case = compose_case(
        model=model_input, hardware=resolved_sku, topology_preset=topo_preset,
        dp=arm.dp, tp=arm.tp, ep=arm.ep, pp=arm.pp, dcp=arm.dcp, pcp=arm.pcp, sp=arm.sp,
        num_devices=eff_nd, layers=layers, quant=quant_arg, va_recommended=va_rec,
        prompt_tokens=prompt_tok, output_tokens=out_tok, concurrency=max(1, int(concurrency)),
        max_model_len=max(prompt_tok + out_tok + DEFAULT_CACHE_BLOCK_SIZE, DEFAULT_SEQ_MIN * 2),
        mtp_proposal_tokens=int(spec.mtp_proposal_tokens) if phase == "decode" else 0,
        mtp_acceptance_length=spec.mtp_acceptance_length,
        ttft_slo_ms=spec.ttft_slo_ms, tpot_slo_ms=spec.tpot_slo_ms,
        q_proj_tp=arm.q_proj_tp or 1, o_proj_tp=arm.o_proj_tp or 1,
        dcp_linear_tp=arm.dcp_linear_tp or 1, shared_expert_tp=arm.shared_expert_tp or 1,
        graph_capture_mode=("full" if phase == "decode" else "none"),
        feature_track=feature_track,
        deployment_mode=arm.deployment_mode or spec.deployment_mode,
        _stack_phase=str(phase),
    )
    if arm.sparse_kv_offload:
        options = raw_case["runtime"]["metadata"]["single_spine"]["contract_inputs"]["requested_options"]
        options["sparse_kv_offload"] = True
    if int((raw_case.get("model") or {}).get("num_experts") or 0) > 0:
        rt_par = dict((raw_case.get("runtime") or {}).get("parallel") or {})
        rt_par["expert_tp"] = int(arm.routed_expert_tp)
        raw_case["runtime"]["parallel"] = rt_par
    parsed = parse_case(raw_case)
    if phase == "prefill":
        chunk = min(prompt_tok, DEFAULT_PREFILL_CHUNK_CAP)
        step_req = StepRequest(phase="prefill", tokens=chunk, context=max(0, prompt_tok - chunk), sequences=max(1, int(concurrency)), scope="model")
    else:
        step_req = StepRequest(phase="decode", tokens=q_tok, context=prompt_tok, sequences=max(1, int(concurrency)), scope="model")
    return parsed, step_req


def _evaluate_matrix_cell(
    *,
    model_ref: str | Path | Mapping[str, Any],
    model_id: str,
    sku: str,
    topo_preset: str | None,
    nom_spec: HardwareNominalSpec,
    arm: ParallelArmSpec,
    arm_display_id: str,
    phase: PhaseKind,
    cliff: SeqCliffPoint,
    conc: int,
    stage: str,
    spec: MatrixSpec,
    layers: int | None,
    feature_track: str,
    usable_host_ddr_bytes: int | None,
) -> tuple[
    HbmAdmissibilityReceipt,
    StepSummary,
    list[OperatorMatrixRow],
    dict[str, list[ReverseIndexEntry]],
    dict[str, CanonicalKernelKey],
    tuple[tuple[str, ...], tuple[tuple[str, str], ...]] | None,
]:
    cell_id = _short_digest((model_id, sku, topo_preset or "", phase, cliff.seq_len, conc, arm_display_id, stage), "c-")
    parsed_case, step_req = _compose_cell_case(
        model_ref, sku, arm=arm, phase=phase, seq_len=cliff.seq_len,
        concurrency=conc, spec=spec, layers=layers, feature_track=feature_track,
        topology_preset_override=topo_preset,
    )
    receipt, _ledger = evaluate_hbm_admissibility(
        parsed_case, phase=phase, seq_len=cliff.seq_len, concurrency=conc,
        cell_id=cell_id, usable_host_ddr_bytes=usable_host_ddr_bytes,
    )
    if not receipt.admissible:
        num_dies = max(1, int(arm.num_devices or (arm.dp * arm.tp * arm.pp * arm.pcp)))
        infeasible_step = StepSummary(
            cell_id=cell_id, model_id=model_id, sku=sku, soc_arch=nom_spec.soc_arch,
            phase=phase, seq_len=cliff.seq_len, concurrency=conc, parallel_arm=arm_display_id,
            num_dies=num_dies, admissible=False, sim_step_us=0.0, l_star_step_us=0.0,
            active_weight_bytes=0, kv_read_bytes=0, new_kv_write_bytes=0,
            total_step_hbm_rw_bytes=0, total_step_cube_flops=0,
            model_mbu_pct=0.0, hbm_bus_util_pct=0.0, step_sim_mfu_pct=0.0,
        )
        return receipt, infeasible_step, [], {}, {}, None
    bundle = build_export_bundle(parsed_case, request=step_req, apply_target_envelope=(stage == "after"))
    cell_rows, cell_rev, cell_keys, step_sum, dag = project_matrix_cell(
        bundle, parsed_case=parsed_case, topology=MatrixCaseTopology(parsed_case.machine, parsed_case.runtime.parallel), step_req=step_req,
        cell_id=cell_id, model_id=model_id, sku=sku, nominal_spec=nom_spec,
        phase=phase, seq_len=cliff.seq_len, cliff_kind=cliff.cliff_kind,
        concurrency=conc, arm=arm, arm_display_id=arm_display_id, stage=stage,
    )
    return receipt, step_sum, cell_rows, cell_rev, cell_keys, dag


def _evaluate_arm_grid(
    *,
    model_ref: str | Path | Mapping[str, Any],
    model_spec: ModelSpec,
    model_id: str,
    r_sku: str,
    topo_preset: str | None,
    nom_spec: HardwareNominalSpec,
    device: Device,
    arm: ParallelArmSpec,
    arm_disp: str,
    spec: MatrixSpec,
    layers: int | None,
    feature_track: str,
    include_abi_rejection: bool,
    usable_host_ddr_bytes: int | None,
    all_cliffs: list[SeqCliffPoint],
    all_receipts: list[HbmAdmissibilityReceipt],
    all_rows: list[OperatorMatrixRow],
    all_steps: list[StepSummary],
    rev_index: dict[str, list[ReverseIndexEntry]],
    canonical_keys: dict[str, CanonicalKernelKey],
    step_dags: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]],
) -> None:
    abi_div = _resolve_local_kv_abi_divisor(model_spec, arm)
    for conc in spec.concurrencies:
        cliffs = derive_physical_seq_cliffs(
            model_spec, device, arm,
            seq_min=spec.seq_min, seq_max=spec.seq_max, anchor_ladder=spec.anchor_ladder,
            concurrency=conc, cliff_budget_per_arm=spec.cliff_budget_per_arm,
            auto_physical_cliffs=spec.auto_physical_cliffs,
            sparse_topk_buffer_size=(DEFAULT_HISPARSE_TOPK_BUFFER if arm.sparse_kv_offload else None),
            local_kv_abi_divisor=abi_div, include_abi_rejection=include_abi_rejection,
        )
        all_cliffs.extend(cliffs)
        exec_cliffs = [c for c in cliffs if c.split != "abi_rejection"]
        cells = [(phase, cliff, stage) for phase in spec.phases for cliff in exec_cliffs for stage in spec.stages]
        for phase, cliff, stage in cells:
            receipt, step_sum, cell_rows, cell_rev, cell_keys, dag = _evaluate_matrix_cell(
                model_ref=model_ref, model_id=model_id, sku=r_sku,
                topo_preset=topo_preset, nom_spec=nom_spec,
                arm=arm, arm_display_id=arm_disp, phase=phase, cliff=cliff,
                conc=conc, stage=stage, spec=spec, layers=layers,
                feature_track=feature_track, usable_host_ddr_bytes=usable_host_ddr_bytes,
            )
            all_receipts.append(receipt)
            all_steps.append(step_sum)
            all_rows.extend(cell_rows)
            canonical_keys.update(cell_keys)
            if dag is not None:
                step_dags[step_sum.cell_id] = dag
            for cid, entries in cell_rev.items():
                rev_index[cid].extend(entries)


def load_campaign_manifest(campaign: CampaignManifest | Mapping[str, Any] | str | Path) -> CampaignManifest:
    """Load and cryptographically verify a ``mindie-bench-campaign/1`` manifest."""
    if isinstance(campaign, CampaignManifest):
        return verify_campaign_integrity(campaign.to_dict(include_seal=True), verify_case_raw_sha256=True)
    if isinstance(campaign, (str, Path)):
        p = Path(campaign)
        try:
            raw_bytes = p.read_bytes()
        except TimeoutError:
            raise
        except OSError as exc:
            raise ModelingError(f"campaign_read_failed:{p.name}:{exc}") from exc
        if len(raw_bytes) > MAX_CAMPAIGN_JSON_BYTES:
            raise ModelingError(f"campaign_json_too_large:{p.name}")
        raw_map = json.loads(raw_bytes.decode("utf-8"))
        return verify_campaign_integrity(raw_map, base_dir=p.parent, verify_case_raw_sha256=True)
    return verify_campaign_integrity(campaign, verify_case_raw_sha256=True)


def _match_campaign_plan(
    manifest: OperatorMatrixManifest,
    camp_manifest: CampaignManifest,
) -> BenchPlanV2:
    sku = camp_manifest.version_fingerprint.sku
    for include_fab in (False, True):
        plans = _build_bench_plans_by_sku_pure(manifest, include_fabric=include_fab)
        sku_plan = plans.get(sku)
        if sku_plan is not None and camp_manifest.plan_sha256 == sku_plan.plan_sha256:
            return sku_plan
    raise ModelingError(
        f"campaign_plan_mismatch:sku={sku}:plan_sha256={camp_manifest.plan_sha256}"
    )


def _sku_scoped_manifest(manifest: OperatorMatrixManifest, sku: str) -> OperatorMatrixManifest:
    if len(manifest.nominal_specs) <= 1 and all(r.sku == sku for r in manifest.rows):
        return manifest
    sku_rows = tuple(r for r in manifest.rows if r.sku == sku)
    sku_steps = tuple(s for s in manifest.step_summaries if s.sku == sku)
    sku_cids = {r.bench_case_id for r in sku_rows}
    sku_rev = {
        cid: tuple(e for e in entries if e.sku == sku)
        for cid, entries in manifest.reverse_index.items()
        if any(e.sku == sku for e in entries)
    }
    sku_keys = {
        cid: ck for cid, ck in manifest.canonical_keys.items()
        if cid in sku_cids or cid in sku_rev
    }
    sku_nom = {sku: manifest.nominal_specs[sku]} if sku in manifest.nominal_specs else manifest.nominal_specs
    return replace(
        manifest,
        nominal_specs=sku_nom,
        rows=sku_rows,
        step_summaries=sku_steps,
        reverse_index=sku_rev,
        canonical_keys=sku_keys,
    )


def enrich_manifest_with_campaign(
    manifest: OperatorMatrixManifest,
    campaign: CampaignManifest | Mapping[str, Any] | str | Path,
) -> tuple[OperatorMatrixManifest, CampaignManifest]:
    """Verify and attach a ``mindie-bench-campaign/1`` manifest onto a pre-built ``OperatorMatrixManifest``."""
    camp_manifest = load_campaign_manifest(campaign)
    if manifest.campaign_id == camp_manifest.campaign_id:
        return manifest, camp_manifest
    sku_plan = _match_campaign_plan(manifest, camp_manifest)
    sku_matrix = _sku_scoped_manifest(manifest, camp_manifest.version_fingerprint.sku)
    report = reconcile_campaign(camp_manifest, plan=sku_plan, matrix=sku_matrix, strict=False)
    return enrich_operator_matrix(manifest, camp_manifest, report), camp_manifest


def build_operator_matrix(
    spec: MatrixSpec,
    *,
    campaign: CampaignManifest | Mapping[str, Any] | str | Path | None = None,
    layers: int | None = None,
    feature_track: str = "shipping",
    include_abi_rejection: bool = False,
    usable_host_ddr_bytes: int | None = None,
) -> OperatorMatrixManifest:
    """[Cohesive-Pipeline] Evaluate a multi-model operator matrix via ``PredictionSpine`` and pure export view."""
    profiles = ascend_profiles()
    nominal_specs: dict[str, HardwareNominalSpec] = {}
    devices_by_sku: dict[str, Device] = {}
    sku_targets: list[tuple[str, str, str | None]] = []
    seen_targets: set[tuple[str, str | None]] = set()
    presets_per_sku: dict[str, set[str | None]] = defaultdict(set)
    for raw_sku in spec.skus:
        r_sku, preset = resolve_hardware_alias(raw_sku)
        if r_sku not in profiles:
            raise ModelingError(f"matrix_unknown_sku:{raw_sku}")
        if (r_sku, preset) not in seen_targets:
            seen_targets.add((r_sku, preset))
            sku_targets.append((raw_sku, r_sku, preset))
            presets_per_sku[r_sku].add(preset)
        if r_sku not in nominal_specs:
            nominal_specs[r_sku] = HardwareNominalSpec.from_ascend_profile(r_sku, profiles[r_sku])
            _m, dev = _hardware_machine_direct(r_sku)
            devices_by_sku[r_sku] = dev

    all_cliffs: list[SeqCliffPoint] = []
    all_receipts: list[HbmAdmissibilityReceipt] = []
    all_rows: list[OperatorMatrixRow] = []
    all_steps: list[StepSummary] = []
    rev_index: dict[str, list[ReverseIndexEntry]] = defaultdict(list)
    canonical_keys: dict[str, CanonicalKernelKey] = {}
    step_dags: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = {}

    for model_ref in spec.models:
        model_spec = resolve_model_spec_public(model_ref)
        model_id = _resolve_model_label(model_ref, model_spec)
        for raw_sku, r_sku, topo_preset in sku_targets:
            arms, skipped_arms = enumerate_parallel_arms(
                model_spec, raw_sku, spec.parallel_arms,
                model_ref=model_ref, deployment_mode=spec.deployment_mode,
                ttft_slo_ms=spec.ttft_slo_ms, tpot_slo_ms=spec.tpot_slo_ms,
                seq_len=spec.seq_min, layers=layers, feature_track=feature_track,
            )
            if spec.parallel_arms and not arms:
                raise ModelingError(f"no_feasible_parallel_arms:{model_id}:{raw_sku}:{skipped_arms}")
            disambig_preset = topo_preset if (topo_preset and len(presets_per_sku[r_sku]) > 1) else None
            for arm in arms:
                arm_disp = f"{arm.arm_id}@{disambig_preset}" if disambig_preset else arm.arm_id
                _evaluate_arm_grid(
                    model_ref=model_ref, model_spec=model_spec, model_id=model_id,
                    r_sku=r_sku, topo_preset=topo_preset, nom_spec=nominal_specs[r_sku],
                    device=devices_by_sku[r_sku], arm=arm, arm_disp=arm_disp, spec=spec,
                    layers=layers, feature_track=feature_track,
                    include_abi_rejection=include_abi_rejection,
                    usable_host_ddr_bytes=usable_host_ddr_bytes,
                    all_cliffs=all_cliffs, all_receipts=all_receipts,
                    all_rows=all_rows, all_steps=all_steps,
                    rev_index=rev_index, canonical_keys=canonical_keys, step_dags=step_dags,
                )

    manifest = finalize_operator_matrix_manifest(
        spec=spec, nominal_specs=nominal_specs, cliffs=all_cliffs, hbm_receipts=all_receipts,
        rows=all_rows, step_summaries=all_steps, reverse_index=rev_index,
        canonical_keys=canonical_keys, step_dags=step_dags,
    )
    return enrich_manifest_with_campaign(manifest, campaign)[0] if campaign is not None else manifest


def build_bench_plans_by_sku(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest,
    *,
    include_fabric: bool = True,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> dict[str, BenchPlanV2]:
    """Compile per-SKU ``mindie-bench-plan/2`` plans backed by ``build_operator_matrix``."""
    manifest = (
        spec_or_manifest if isinstance(spec_or_manifest, OperatorMatrixManifest)
        else build_operator_matrix(spec_or_manifest, layers=layers, feature_track=feature_track)
    )
    return _build_bench_plans_by_sku_pure(manifest, include_fabric=include_fabric)


def build_bench_plan(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest,
    *,
    sku: str | None = None,
    include_fabric: bool = True,
    compat_v1: bool = False,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> BenchPlanV2 | dict[str, Any]:
    """Compile one ``mindie-bench-plan/2`` plan backed by ``build_operator_matrix``."""
    manifest = (
        spec_or_manifest if isinstance(spec_or_manifest, OperatorMatrixManifest)
        else build_operator_matrix(spec_or_manifest, layers=layers, feature_track=feature_track)
    )
    return _build_bench_plan_pure(
        manifest, sku=sku, include_fabric=include_fabric, compat_v1=compat_v1,
    )


def _balanced_alltoallv_matrix(payload_bytes: int, participants: int) -> tuple[tuple[int, ...], ...]:
    base, rem = divmod(payload_bytes, participants)
    return tuple(
        tuple(base + (1 if ((col - row) % participants) < rem else 0) for col in range(participants))
        for row in range(participants)
    )


def build_fabric_operator_curve_rows(
    nominal_specs: Mapping[str, HardwareNominalSpec],
    *,
    measured_by_case_id: Mapping[str, tuple[float, float]] | None = None,
) -> list[FabricOperatorCurvePoint]:
    """Evaluate fabric collective scaling curves via live ``LoweredCollective`` and ``Engine``."""
    meas_map = measured_by_case_id or {}
    points: list[FabricOperatorCurvePoint] = []
    for sku, nom_spec in sorted(nominal_specs.items()):
        machine, _die = _hardware_machine_direct(sku)
        topo = Topology(machine, ParallelSpec(tp=len(machine.dies)))
        topo_resources = topo.resources()
        hw_view = build_hardware_view(sku)
        raw_cases = build_fabric_cases(hw_view)
        v2_cases = _fabric_v2_cases_for_sku(sku, nom_spec.soc_arch)
        for fab, v2_case in zip(raw_cases, v2_cases, strict=False):
            op_type = str(fab["recipe"])
            coll_name = _FABRIC_PROTOCOL_COLLECTIVES.get(op_type)
            if coll_name is None:
                raise ModelingError(f"unknown_fabric_collective:{op_type}")
            route = str(fab["route"])
            group_ranks = tuple(int(r) for r in fab["group_ranks"])
            participants = len(group_ranks)
            payload_b = max(1, int(fab["fabric_bytes"]))
            api_bytes = float(payload_b) / float(participants) if coll_name == "allgather" else float(payload_b)
            lower_kw: dict[str, Any] = {}
            if coll_name == "alltoallv":
                matrix = _balanced_alltoallv_matrix(payload_b, participants)
                splits = (payload_b,) * participants
                lower_kw = {
                    "peer_matrix": matrix,
                    "send_splits": splits,
                    "recv_splits": splits,
                }
            lowered = lower_collective(
                coll_name,
                group_ranks,
                topo,
                api_bytes,
                dtype="fp32",
                communicator_id=v2_case.case_id,
                **lower_kw,
            )
            obligations = lowered.directed_obligations()
            occ_bound = occurrence_transport_bound_ms(obligations)
            l_star_us = float(occ_bound[0]) * US_PER_MS if occ_bound is not None else 0.0
            algo_wire_f = float(lowered.total_wire_bytes) / float(max(1, participants))
            algo_wire_b = max(1, int(round(algo_wire_f)))

            engine = Engine(topo_resources)
            ready_by_rank = {rk: engine.submit(f"fabric_ready:r{rk}", latency=0.0) for rk in group_ranks}
            done_by_rank = submit_lowered_collective(
                engine, f"fabric:{v2_case.case_id}", lowered, ready_by_rank,
            )
            engine.advance(until=tuple(done_by_rank.values()), first=False)
            pred_us = float(engine.now_ms) * US_PER_MS

            dur_s = pred_us / US_PER_SECOND if pred_us > 0.0 else 0.0
            channel = FABRIC_ROUTE_LINK_TIERS.get(route, "d2d_intra_node")
            peak_b_s = nom_spec.link_peak_for_tier(channel)
            achieved_bw = (algo_wire_f / dur_s) / BYTES_PER_GB if dur_s > 0.0 else 0.0
            comm_bu = (
                (algo_wire_f / (dur_s * max(peak_b_s, MIN_POSITIVE_DENOM))) * PCT_SCALE
                if dur_s > 0.0 else 0.0
            )
            overhead_us = max(0.0, pred_us - l_star_us)
            bound = "Latency Bound" if overhead_us > l_star_us else "Communication Bound"
            meas_pair = meas_map.get(v2_case.case_id)
            points.append(FabricOperatorCurvePoint(
                case_id=v2_case.case_id,
                op_type=op_type,
                kernel_name=str(v2_case.canonical_key.upstream_abi),
                sku=sku,
                soc_arch=nom_spec.soc_arch,
                route=route,
                participants=participants,
                payload_bytes=payload_b,
                algo_wire_bytes=algo_wire_b,
                nominal_theo_us=round(l_star_us, ROUND_US_DIGITS),
                predicted_us=round(pred_us, ROUND_US_DIGITS),
                measured_p50_us=round(float(meas_pair[0]), ROUND_US_DIGITS) if meas_pair is not None else None,
                measured_p99_us=round(float(meas_pair[1]), ROUND_US_DIGITS) if meas_pair is not None else None,
                bound_type=bound,
                achieved_bw_gb_s=round(achieved_bw, ROUND_PCT_DIGITS),
                comm_bw_util_pct=round(comm_bu, ROUND_PCT_DIGITS),
            ))
    return points


def prepare_operator_matrix_export(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest,
    *,
    campaign: CampaignManifest | Mapping[str, Any] | str | Path | None = None,
    plan_only: bool = False,
    compat_v1: bool = False,
    emit_bench_plan: bool = False,
    include_fabric: bool = True,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> MatrixExportProjection:
    """Prepare matrix tables and optional acquisition plans before entering the writer."""
    verified_campaign = None
    if isinstance(spec_or_manifest, OperatorMatrixManifest):
        manifest = spec_or_manifest
        if campaign is not None:
            manifest, verified_campaign = enrich_manifest_with_campaign(manifest, campaign)
    else:
        manifest = build_operator_matrix(
            spec_or_manifest, campaign=campaign, layers=layers, feature_track=feature_track,
        )
    measured = {
        case.case_id: (case.p50_us, case.p99_us)
        for case in verified_campaign.cases if case.status == "ok" and case.qualified
    } if verified_campaign is not None else None
    fabric_points = (
        build_fabric_operator_curve_rows(manifest.nominal_specs, measured_by_case_id=measured)
        if include_fabric and not plan_only else ()
    )
    plans = _build_bench_plans_by_sku_pure(manifest, include_fabric=include_fabric) if plan_only or emit_bench_plan else {}
    return prepare_operator_matrix(
        manifest, plan_only=plan_only, fabric_points=fabric_points,
        plans=tuple(
            (f"{sku}.bench_plan_v2.json", prepare_blind_plan(plan, manifest))
            for sku, plan in sorted(plans.items())
        ),
        legacy_plans=tuple(
            (f"{sku}.subgraph_plan_v1.json", json.dumps(
                render_subgraph_plan_v1_compat(plan), indent=2, sort_keys=True,
            ).encode() + b"\n")
            for sku, plan in sorted(plans.items()) if compat_v1
        ),
    )


def export_operator_matrix(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest | MatrixExportProjection,
    out_dir: str | Path,
    *,
    campaign: CampaignManifest | Mapping[str, Any] | str | Path | None = None,
    plan_only: bool = False,
    compat_v1: bool = False,
    emit_bench_plan_dir: str | Path | None = None,
    include_fabric: bool = True,
    tar_gz: bool = False,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> MatrixExportReceipt:
    """Evaluate a matrix specification or write a prepared matrix projection."""
    projection = (
        spec_or_manifest if isinstance(spec_or_manifest, MatrixExportProjection)
        else prepare_operator_matrix_export(
            spec_or_manifest, campaign=campaign, plan_only=plan_only, compat_v1=compat_v1,
            emit_bench_plan=emit_bench_plan_dir is not None, include_fabric=include_fabric,
            layers=layers, feature_track=feature_track,
        )
    )
    return _export_operator_matrix_pure(
        projection, out_dir, emit_bench_plan_dir=emit_bench_plan_dir, tar_gz=tar_gz,
    )


__all__ = [
    "build_bench_plan",
    "build_bench_plans_by_sku",
    "build_dual_track_bounds_payload",
    "build_export_bundle",
    "build_fabric_operator_curve_rows",
    "build_operator_matrix",
    "enumerate_parallel_arms",
    "export_comparison_xlsx",
    "export_msprof_trace",
    "export_operator_matrix",
    "resolve_dual_track_bounds",
]


def _resolve_prefill_tokens_and_context(
    solved: Mapping[str, Any],
    parsed_case: Any,
    prompt_tokens: int,
) -> tuple[int, int]:
    """Return evaluated ``(query_tokens, context_tokens)`` honoring persisted pooled prefix hits."""
    for source in (solved.get("best_configuration"), solved.get("pd_pool_summary"), solved):
        if not isinstance(source, Mapping):
            continue
        raw_q = source.get("effective_prefill_tokens")
        raw_ctx = source.get("prefix_hit_tokens")
        if raw_q is not None:
            q_tok = max(1, int(raw_q))
            ctx_tok = max(0, int(raw_ctx or 0))
            return q_tok, ctx_tok
        if raw_ctx is not None:
            ctx_tok = max(0, min(int(raw_ctx), max(0, int(prompt_tokens) - 1)))
            return max(1, int(prompt_tokens) - ctx_tok), ctx_tok
    return _prefill_prefix_split(parsed_case, int(prompt_tokens))


def _bundle_inputs_for_solution(
    solved: Mapping[str, Any],
    *,
    model: str | Mapping[str, Any],
    hardware: str | Mapping[str, Any],
    runtime_stack: str | Mapping[str, Any],
    base_kw: Mapping[str, Any],
    feature_track: str,
    prompt_tokens: int,
    output_tokens: int,
    scope: str,
    phase: str | None = None,
) -> tuple[dict[str, Any], StepRequest, dict[str, Any]]:
    del model, hardware, runtime_stack, base_kw, feature_track
    winner_mode = str(solved.get("winner_mode") or solved.get("deployment_mode") or "")
    is_prefill_only = (
        phase == "prefill" if phase is not None
        else (winner_mode == "pd_prefill" or (winner_mode != "pd_decode" and int(output_tokens) <= 1))
    )
    best = solved.get("best_configuration") or {}
    rec_case = (
        solved.get("prefill_case") or solved.get("recommended_case")
        if is_prefill_only
        else solved.get("decode_case") or solved.get("recommended_case")
    )
    if rec_case is None:
        raise ModelingError(
            "cannot_export_infeasible_deployment:no_feasible_winner_case_available"
        )
    seq = max(1, int(best.get("b_feasible", 1) or 1))
    mtp_n = int(best.get("mtp_proposal_tokens", 0) or 0)
    if is_prefill_only:
        p_tokens, p_context = _resolve_prefill_tokens_and_context(
            solved, parse_case(rec_case), int(prompt_tokens),
        )
        req = StepRequest(
            phase="prefill", tokens=p_tokens, context=p_context,
            sequences=1, scope=scope,
        )
    else:
        req = StepRequest(
            phase="decode", tokens=1 + mtp_n, context=prompt_tokens,
            sequences=seq, scope=scope,
        )
    bundle_meta: dict[str, Any] = {
        "handoff_tpot_ms": (
            0.0 if is_prefill_only else float(best.get("handoff_tpot_ms", 0.0) or 0.0)
        ),
        "deployment_total_dies": int(best.get("used_dies", 0) or 0),
        "pd_pool_summary": (
            dict(solved["pd_pool_summary"])
            if isinstance(solved.get("pd_pool_summary"), Mapping) else None
        ),
    }
    return dict(rec_case), req, bundle_meta


def _export_solution_artifacts(
    *,
    model: str | Mapping[str, Any],
    hardware: str | Mapping[str, Any],
    runtime_stack: str | Mapping[str, Any],
    wf_kw: Mapping[str, Any],
    before_solved: Mapping[str, Any],
    after_solved: Mapping[str, Any],
    prompt_tokens: int,
    output_tokens: int,
    scope: str,
    xlsx_path: str | Path | None,
    trace_path: str | Path | None,
    compare_track: str,
    target_track: str,
    mode: str,
    rewrite_plan: Any = None,
) -> dict[str, Any]:
    """Lazily emit ``--xlsx`` / ``--trace`` with explicit role-tagged Before/After polarity."""
    has_target_after = (mode == "modeling") or (rewrite_plan is not None)
    after_track = target_track if mode == "modeling" else compare_track
    before_case, before_req, before_meta = _bundle_inputs_for_solution(
        before_solved, model=model, hardware=hardware, runtime_stack=runtime_stack,
        base_kw=wf_kw, feature_track=compare_track, prompt_tokens=prompt_tokens,
        output_tokens=output_tokens, scope=scope,
    )
    before_bundle = build_export_bundle(
        before_case, request=before_req, apply_target_envelope=False,
        handoff_tpot_ms=before_meta["handoff_tpot_ms"],
        deployment_total_dies=before_meta["deployment_total_dies"] or None,
        pd_pool_summary=before_meta["pd_pool_summary"],
    )
    if has_target_after:
        after_case, after_req, after_meta = _bundle_inputs_for_solution(
            after_solved, model=model, hardware=hardware, runtime_stack=runtime_stack,
            base_kw=wf_kw, feature_track=after_track, prompt_tokens=prompt_tokens,
            output_tokens=output_tokens, scope=scope,
        )
        after_bundle = build_export_bundle(
            after_case, request=after_req,
            apply_target_envelope=True,
            rewrite_plan=rewrite_plan,
            allow_unbound_formula=(mode == "modeling"),
            handoff_tpot_ms=after_meta["handoff_tpot_ms"],
            deployment_total_dies=after_meta["deployment_total_dies"] or None,
            pd_pool_summary=after_meta["pd_pool_summary"],
        )
    else:
        after_req, after_meta, after_bundle = before_req, before_meta, before_bundle

    out: dict[str, Any] = {
        "mode": mode,
        "compare_track": compare_track,
        "target_track": after_track,
        "phase": after_req.phase,
    }
    if after_meta["pd_pool_summary"]:
        out["pd_pool_summary"] = dict(after_meta["pd_pool_summary"])
    if xlsx_path is not None:
        if has_target_after:
            cmp_req = ComparisonRequest(
                before_case_digest=before_bundle.case_digest,
                after_case_digest=after_bundle.case_digest,
                comparison_policy=(
                    "signed_comparison" if rewrite_plan is not None else "monotonic_optimization"
                ),
                require_model_scope=(scope == "model"),
            )
            receipt = export_comparison_xlsx(
                before_bundle, xlsx_path, after_bundle=after_bundle, comparison_request=cmp_req,
            )
        else:
            target_bundle = after_bundle if has_target_after else before_bundle
            receipt = export_comparison_xlsx(target_bundle, xlsx_path)
        out["xlsx"] = receipt.to_dict()
    if trace_path is not None:
        trace_target = after_bundle if has_target_after else before_bundle
        receipt = export_msprof_trace(trace_target, trace_path)
        out["trace"] = receipt.to_dict()
    return out


def solve_deployment(model, hardware="a3", **kwargs):
    """Solve a deployment and publish any requested artifacts."""
    from mindie_agent.sim.solve import solve_deployment as solve

    return solve(model, hardware, artifact_writer=_export_solution_artifacts, **kwargs)
