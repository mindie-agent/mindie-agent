# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scenario composition and read-only projection of evaluated Sim reporting rows."""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from sys import float_info
from typing import Protocol, TypeAlias, TypeGuard

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.memory_ledger import ResidentMemoryLedger
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot, scalar_present
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import HbmCapacityFailure, ServingDeliveryReceipt
from mindie_agent.sim.schema.json_wire import JsonNull, JsonObject, WireEncoder
from mindie_agent.sim.schema.report import (
    DEFAULT_MIN_BATCHED_TOKENS,
    DEFAULT_MIN_MODEL_LEN,
    DEFAULT_MODEL_LEN_HEADROOM,
    DEFAULT_SCENARIO_OUTPUT_TOKENS,
    DEFAULT_SCENARIO_PROMPT_TOKENS,
    DEPLOYMENT_MODE_LABELS,
    EXPORT_BUNDLE_V3_SCHEMA,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.report import (
    ExportBundle as ReportExportBundle,
)
from mindie_agent.sim.schema.scenario import (
    READY_STATE_SOURCES,
    ReadyStateAssumption,
    ReadyStateSource,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.stack import STACK_TRACKS, StackTrackSpec
from mindie_agent.sim.schema.step import StepRequest

_CaseValue: TypeAlias = (
    "None | JsonNull | bool | int | float | str | Sequence[_CaseValue] | Mapping[str, _CaseValue]"
)
_CaseRecord: TypeAlias = dict[str, _CaseValue]


def _case_record(value: _CaseValue, label: str) -> _CaseRecord:
    if isinstance(value, dict):
        return value
    raise TypeError(f"{label}: expected a mutable case record")


def _is_ready_state_source(value: str) -> TypeGuard[ReadyStateSource]:
    return value in READY_STATE_SOURCES


@dataclass(frozen=True, slots=True)
class ExportBundle(ReportExportBundle):
    """Export wire projection with the sealed winner and challenger origins."""

    winner_origin_sha256: str = ""
    challenger_origin_sha256: str = ""
    resident_memory_ledger: ResidentMemoryLedger | None = None
    delivery: ServingDeliveryReceipt | None = None
    model_binding_sha256: str = ""
    checkpoint_sha256: str = ""

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            **ReportExportBundle.wire_fields(self, encode),
            "winner_origin_sha256": encode(self.winner_origin_sha256),
            "challenger_origin_sha256": encode(self.challenger_origin_sha256),
            "resident_memory_ledger": encode(self.resident_memory_ledger),
            "delivery": encode(self.delivery),
            "model_binding_sha256": encode(self.model_binding_sha256),
            "checkpoint_sha256": encode(self.checkpoint_sha256),
        }


class _BundleReceipt(Protocol):
    @property
    def bundle(self) -> ReportExportBundle: ...


def project_feature_track_report(
    report: Mapping[str, _CaseValue], track: StackTrackSpec,
) -> _CaseRecord:
    """Preserve existing report evidence and fill gaps from active contract bindings."""
    active: dict[Hashable, _CaseRecord] = {}
    entries = report.get("active_mechanisms") or ()
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise TypeError("active_mechanisms: expected a sequence")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError("active_mechanisms: expected a mechanism record")
        mechanism_id = entry["id"]
        if not isinstance(mechanism_id, Hashable):
            raise TypeError("active_mechanisms: expected a hashable id")
        active[mechanism_id] = dict(entry)
    for binding in track.active_bindings:
        if binding.mechanism_id not in active:
            active[binding.mechanism_id] = {
                **binding.to_dict(), "id": binding.mechanism_id,
            }
    return {**report, "active_mechanisms": list(active.values())}


def resolve_hardware_alias(
    hardware: str, topology_preset: str | None = None,
) -> tuple[str, str | None]:
    """Expand CLI hardware/pod aliases via single-source ``compose.inputs``."""
    from mindie_agent.sim.compose.inputs import (
        HARDWARE_ALIASES,
        HARDWARE_TOPOLOGY_ALIASES,
        _resolve_hardware,
    )

    raw = str(hardware or "").strip()
    key = raw.lower()
    if key in HARDWARE_TOPOLOGY_ALIASES:
        sku, preset = HARDWARE_TOPOLOGY_ALIASES[key]
        return sku, (topology_preset if topology_preset is not None else preset)
    if key in HARDWARE_ALIASES:
        return HARDWARE_ALIASES[key], topology_preset
    sku, _backend, alias_preset = _resolve_hardware(raw)
    return sku, (topology_preset if topology_preset is not None else (alias_preset or None))


_VALID_EXPORT_PHASES = frozenset({"decode", "prefill", "denoise_step"})


def _resolve_export_phase(
    phase: str | None, mode: str | None, *,
    ttft_slo_ms: float | None, tpot_slo_ms: float | None,
) -> str:
    requested = str(phase or "").strip().lower()
    if requested and requested not in _VALID_EXPORT_PHASES:
        raise ModelingError(f"invalid_export_phase:{phase!r}")
    if requested == "denoise_step" and mode not in (None, "colocated"):
        raise ModelingError(f"denoise_step_requires_colocated_export:{mode}")
    if mode == "pd_decode":
        if ttft_slo_ms is not None:
            raise ModelingError("pd_decode_forbids_ttft_slo_ms")
        if requested == "prefill":
            raise ModelingError("pd_decode_forbids_prefill_phase")
        return "decode"
    if mode == "pd_prefill":
        if tpot_slo_ms is not None:
            raise ModelingError("pd_prefill_forbids_tpot_slo_ms")
        if requested == "decode":
            raise ModelingError("pd_prefill_forbids_decode_phase")
        return "prefill"
    return requested or "decode"


def compose_export_case(
    model: str | Path | Mapping[str, _CaseValue],
    hardware: str,
    *,
    topology_preset: str | None = None,
    dp: int = 1,
    tp: int = 1,
    dcp: int = 1,
    ep: int = 1,
    pp: int = 1,
    pcp: int = 1,
    prompt_tokens: int = DEFAULT_SCENARIO_PROMPT_TOKENS,
    output_tokens: int = DEFAULT_SCENARIO_OUTPUT_TOKENS,
    concurrency: int = 1,
    tpot_slo_ms: float | None = None,
    ttft_slo_ms: float | None = None,
    mtp_proposal_tokens: int = 0,
    mtp_acceptance_length: float = 1.0,
    spec_method: str | None = None,
    feature_track: str = "shipping",
    quant: str | None = None,
    kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None,
    engram_cpu_offload: bool | None = None,
    deployment_mode: str | None = None,
    runtime_stack: str | Path | Mapping[str, _CaseValue] | None = None,
    phase: str | None = None,
    ready_state_source: str = "pre_populated_hbm",
    exclude_optimizations: Sequence[str] = (),
    role: str | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    enable_chunked_prefill: bool | None = None,
    max_model_len: int | None = None,
    prefix_tokens: int | None = None,
    local_tp_axes: Mapping[str, int] | None = None,
    diffusion_options: Mapping[str, _CaseValue] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> tuple[_CaseRecord, StepRequest]:
    """Compose a 4-mode validated scenario returning ``(case_dict, StepRequest)``."""
    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.compose.runtime import resolve_step_contracts

    canonical_track = str(feature_track or "").strip().lower()
    if canonical_track not in STACK_TRACKS:
        raise ModelingError(
            f"invalid_stack_track:{feature_track!r}:expected one of {sorted(STACK_TRACKS)}"
        )

    validated_mode = None if deployment_mode is None else validate_deployment_mode(deployment_mode)
    eff_phase = _resolve_export_phase(
        phase if phase is not None or output_tokens != 1 or validated_mode == "pd_decode" else "prefill",
        validated_mode, ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
    )

    sku, resolved_preset = resolve_hardware_alias(hardware, topology_preset)
    spec_toks = max(0, int(mtp_proposal_tokens))
    conc = max(1, int(concurrency))
    p_tok = max(1, int(prompt_tokens))
    latent_tokens = (diffusion_options or {}).get("latent_patches")
    if latent_tokens is None:
        latent_tokens = p_tok
        if diffusion_options is not None and "latent_patches" in diffusion_options:
            diffusion_options = {**diffusion_options, "latent_patches": latent_tokens}
    o_tok = max(1, int(output_tokens))
    min_batched = max(
        p_tok * conc if eff_phase == "prefill" else conc * (1 + spec_toks),
        DEFAULT_MIN_BATCHED_TOKENS,
    )
    model_len = max(p_tok + o_tok + DEFAULT_MODEL_LEN_HEADROOM, DEFAULT_MIN_MODEL_LEN)
    compose_kw: dict[str, _CaseValue | Path] = {
        "admission_mode": admission_mode,
        "tp": max(1, int(tp)),
        "dp": max(1, int(dp)),
        "ep": max(1, int(ep)),
        "pp": max(1, int(pp)),
        "dcp": max(1, int(dcp)),
        "pcp": max(1, int(pcp)),
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
        "concurrency": conc,
        "max_num_seqs": max(1, int(max_num_seqs)) if max_num_seqs is not None else max(conc, 1),
        "max_num_batched_tokens": (
            max(1, int(max_num_batched_tokens)) if max_num_batched_tokens is not None else min_batched
        ),
        "max_model_len": max(1, int(max_model_len)) if max_model_len is not None else model_len,
        "mtp_proposal_tokens": spec_toks,
        "mtp_acceptance_length": float(mtp_acceptance_length),
        "_stack_phase": eff_phase,
        "feature_track": canonical_track,
    }
    if enable_chunked_prefill is not None:
        compose_kw["enable_chunked_prefill"] = bool(enable_chunked_prefill)
    if prefix_tokens is not None and int(prefix_tokens) > 0:
        compose_kw["prefix_tokens"] = int(prefix_tokens)
    if role is not None:
        compose_kw["role"] = str(role)
    if local_tp_axes:
        for axis, width in local_tp_axes.items():
            if int(width) > 1:
                compose_kw[str(axis)] = int(width)
    if tpot_slo_ms is not None:
        compose_kw["tpot_slo_ms"] = float(tpot_slo_ms)
    if validated_mode == "pd_prefill" and ttft_slo_ms is None:
        # The scenario contract requires a finite TTFT ceiling for this role.
        compose_kw["ttft_slo_ms"] = float_info.max
    elif ttft_slo_ms is not None:
        compose_kw["ttft_slo_ms"] = float(ttft_slo_ms)
    if resolved_preset:
        compose_kw["topology_preset"] = resolved_preset
    if runtime_stack is not None:
        compose_kw["runtime_stack"] = runtime_stack
    if diffusion_options is not None:
        compose_kw["diffusion_options"] = diffusion_options
    if quant is not None:
        compose_kw["quant"] = quant
    if spec_method is not None:
        compose_kw["spec_method"] = spec_method
    if kv_cache_dtype is not None:
        compose_kw["kv_cache_dtype"] = kv_cache_dtype
    if indexer_kv_dtype is not None:
        compose_kw["indexer_kv_dtype"] = indexer_kv_dtype
    if engram_cpu_offload is not None:
        compose_kw["engram_cpu_offload"] = bool(engram_cpu_offload)
    if validated_mode is not None:
        compose_kw["deployment_mode"] = validated_mode
    compose_kw["exclude_optimizations"] = tuple(exclude_optimizations)

    # Axis overrides are dynamic compose_case keywords, validated by the composer.
    compose: partial[_CaseRecord] = partial(compose_case)
    case_dict = compose(model=model, hardware=sku, **compose_kw)
    runtime = _case_record(case_dict.setdefault("runtime", {}), "runtime")
    rt_meta = _case_record(runtime.setdefault("metadata", {}), "runtime.metadata")
    spine = rt_meta.get("single_spine", {})
    if not isinstance(spine, Mapping):
        raise TypeError("single_spine: expected a case record")
    is_diffusion = spine.get("workload_domain") == "diffusion"
    if is_diffusion and phase is None:
        eff_phase = _resolve_export_phase(
            "denoise_step", validated_mode, ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
        )
    rt_meta["feature_track"] = canonical_track
    if validated_mode is not None:
        rt_meta["deployment_mode"] = validated_mode
    if validated_mode == "pd_decode":
        if not _is_ready_state_source(ready_state_source):
            raise ModelingError(f"ready_state_source_invalid:{ready_state_source!r}")
        ready = ReadyStateAssumption(
            source=ready_state_source,
            context_tokens=p_tok,
            layout="paged_kv",
        )
        rt_meta["ready_state_assumption"] = {
            "source": ready.source,
            "context_tokens": ready.context_tokens,
            "layout": ready.layout,
        }

    if eff_phase == "denoise_step":
        if not is_diffusion:
            raise ModelingError("denoise_step_requires_diffusion_model")
        if ttft_slo_ms is not None or tpot_slo_ms is not None or spec_toks:
            raise ModelingError("denoise_step_forbids_llm_slo_and_speculation")
        if not isinstance(latent_tokens, int):
            raise ModelingError("denoise_step_requires_integer_latent_patches")
        step_req = StepRequest(phase="denoise_step", tokens=latent_tokens, context=0, sequences=conc,
                               scope="model", admission_mode=admission_mode)
    elif eff_phase == "prefill":
        step_req = StepRequest(phase="prefill", tokens=p_tok, context=0, sequences=conc,
                               scope="model", admission_mode=admission_mode)
    else:
        step_req = StepRequest(
            phase="decode", tokens=1 + spec_toks, context=p_tok, sequences=conc, scope="model",
            admission_mode=admission_mode,
        )
    _, _, lowering = resolve_step_contracts(case_dict, step_req)
    feature_report = rt_meta.get("feature_track_report")
    if lowering.track_spec.present:
        if not feature_report:
            feature_report = {}
        if not isinstance(feature_report, Mapping):
            raise TypeError("feature_track_report: expected a case record")
        feature_report = project_feature_track_report(feature_report, lowering.track_spec.value)
    if feature_report is not None:
        if not isinstance(feature_report, Mapping):
            raise TypeError("feature_track_report: expected a case record")
        rt_meta["feature_track_report"] = {**feature_report, "feature_track": canonical_track}
    return case_dict, step_req


def project_bundle(receipt: _BundleReceipt) -> ReportExportBundle:
    """Project v3 provenance from the sealed export rows."""
    bundle = receipt.bundle
    if isinstance(bundle, ExportBundle):
        return seal_delivery(bundle)
    if not bundle.kpi_receipt.present:
        return bundle
    decision = bundle.comparison_decision
    return seal_delivery(_surface_bundle(
        bundle, schema=EXPORT_BUNDLE_V3_SCHEMA,
        winner_origin_sha256=decision.value.winner_origin_sha256 if decision.present else bundle.origin_receipt_sha256,
        challenger_origin_sha256=decision.value.challenger_origin_sha256 if decision.present else "",
    ))


def _surface_bundle(
    bundle: ReportExportBundle, *, schema: str, winner_origin_sha256: str = "", challenger_origin_sha256: str = "",
) -> ExportBundle:
    """Promote a report bundle without serializing or copying its evidence."""
    return ExportBundle(
        schema=schema,
        model_name=bundle.model_name,
        hardware_sku=bundle.hardware_sku,
        phase=bundle.phase,
        scope=bundle.scope,
        graph_id=bundle.graph_id,
        tokens_per_seq=bundle.tokens_per_seq,
        context_tokens=bundle.context_tokens,
        sequences=bundle.sequences,
        step_span_us=bundle.step_span_us,
        operator_sum_us=bundle.operator_sum_us,
        step_l_star_lean_us=bundle.step_l_star_lean_us,
        step_certificate_valid=bundle.step_certificate_valid,
        step_tight_resources=bundle.step_tight_resources,
        throughput_tokens_per_s=bundle.throughput_tokens_per_s,
        throughput_per_die_tokens_per_s=bundle.throughput_per_die_tokens_per_s,
        network_cube_mfu=bundle.network_cube_mfu,
        network_vec_mfu=bundle.network_vec_mfu,
        network_mbu=bundle.network_mbu,
        network_link_util=bundle.network_link_util,
        network_roofline_efficiency=bundle.network_roofline_efficiency,
        exposed_breakdown_us=bundle.exposed_breakdown_us,
        bottleneck_mix=bundle.bottleneck_mix,
        hardware_peaks=bundle.hardware_peaks,
        operators=bundle.operators,
        pipelines=bundle.pipelines,
        gap_radar=bundle.gap_radar,
        memory_ledger=bundle.memory_ledger,
        reconciliation=bundle.reconciliation,
        archetypes=bundle.archetypes,
        full_trace_schedule=bundle.full_trace_schedule,
        total_target_layers=bundle.total_target_layers,
        total_draft_layers=bundle.total_draft_layers,
        graph_capture_mode=bundle.graph_capture_mode,
        feature_track=bundle.feature_track,
        hardware_die_summary=bundle.hardware_die_summary,
        topology_preset=bundle.topology_preset,
        deployment_mode=bundle.deployment_mode,
        prompt_tokens=bundle.prompt_tokens,
        output_tokens=bundle.output_tokens,
        tpot_slo_ms=bundle.tpot_slo_ms,
        ttft_slo_ms=bundle.ttft_slo_ms,
        spec_method=bundle.spec_method,
        spec_proposals=bundle.spec_proposals,
        avg_accepted_tokens=bundle.avg_accepted_tokens,
        sequence_parallel=bundle.sequence_parallel,
        target_envelope_applied=bundle.target_envelope_applied,
        parallelism_codesign_note=bundle.parallelism_codesign_note,
        n_tok_per_die=bundle.n_tok_per_die,
        us_per_tok_die=bundle.us_per_tok_die,
        sla_regime=bundle.sla_regime,
        sla_slack_ms=bundle.sla_slack_ms,
        semantic_audit_triggers=bundle.semantic_audit_triggers,
        macro_wall_trigger=bundle.macro_wall_trigger,
        rewrite_plan_sha256=bundle.rewrite_plan_sha256,
        rewrite_verification_passed=bundle.rewrite_verification_passed,
        recommended_checkpoint=bundle.recommended_checkpoint,
        va_serving_rules_summary=bundle.va_serving_rules_summary,
        analysis_mode=bundle.analysis_mode,
        binding_state=bundle.binding_state,
        has_unbound_formula_ops=bundle.has_unbound_formula_ops,
        handoff_tpot_ms=bundle.handoff_tpot_ms,
        cluster_concurrency=bundle.cluster_concurrency,
        deployment_total_dies=bundle.deployment_total_dies,
        pd_pool_summary=bundle.pd_pool_summary,
        calibration_basis=bundle.calibration_basis,
        applied_edit_receipts=bundle.applied_edit_receipts,
        effective_config=bundle.effective_config,
        serve_script_supplied=bundle.serve_script_supplied,
        per_layer_timings=bundle.per_layer_timings,
        co_design_opportunities=bundle.co_design_opportunities,
        stage_waterfall=bundle.stage_waterfall,
        step_span_ns=bundle.step_span_ns,
        idle_or_wait_ns=bundle.idle_or_wait_ns,
        step_l_star_ns=bundle.step_l_star_ns,
        case_digest=bundle.case_digest,
        execution_key_sha256=bundle.execution_key_sha256,
        engine_step_receipt=bundle.engine_step_receipt,
        reverted_to_native_baseline=bundle.reverted_to_native_baseline,
        host_launch_us=bundle.host_launch_us,
        graph_launch_us=bundle.graph_launch_us,
        h2d_startup_us=bundle.h2d_startup_us,
        dual_track_bounds=bundle.dual_track_bounds,
        stack_label=bundle.stack_label,
        origin_receipt_sha256=bundle.origin_receipt_sha256,
        resolved_deployment_sha256=bundle.resolved_deployment_sha256,
        workload_binding_sha256=bundle.workload_binding_sha256,
        representative_detail_ref=bundle.representative_detail_ref,
        kpi_receipt=bundle.kpi_receipt,
        five_level_ladder=bundle.five_level_ladder,
        dual_bound_certificate=bundle.dual_bound_certificate,
        step_bound_chain_witness=bundle.step_bound_chain_witness,
        sla_ramp=bundle.sla_ramp,
        workload_distribution=bundle.workload_distribution,
        variable_length_tax=bundle.variable_length_tax,
        feature_viabilities=bundle.feature_viabilities,
        framework_capability_gaps=bundle.framework_capability_gaps,
        kernel_design_cards=bundle.kernel_design_cards,
        graph_segments=bundle.graph_segments,
        subgraph_region_summaries=bundle.subgraph_region_summaries,
        stream_tracks=bundle.stream_tracks,
        stream_sync_edges=bundle.stream_sync_edges,
        layer_deltas=bundle.layer_deltas,
        per_die_metrics=bundle.per_die_metrics,
        step_capture_summary=bundle.step_capture_summary,
        non_kernel_ledger=bundle.non_kernel_ledger,
        non_kernel_ledger_ref=bundle.non_kernel_ledger_ref,
        accuracy_verdict=bundle.accuracy_verdict,
        dit_schedule_summary=bundle.dit_schedule_summary,
        comparison_decision=bundle.comparison_decision,
        infeasible_receipt=bundle.infeasible_receipt,
        repro_argv=bundle.repro_argv,
        repro_cmd=bundle.repro_cmd,
        repro_status=bundle.repro_status,
        trace_pipe_detail_mode=bundle.trace_pipe_detail_mode,
        sharding_summary=bundle.sharding_summary,
        cache_abi_summary=bundle.cache_abi_summary,
        feature_receipt=bundle.feature_receipt,
        tiered_optimization_ladder=bundle.tiered_optimization_ladder,
        subgraph_conservation=bundle.subgraph_conservation,
        winner_origin_sha256=winner_origin_sha256,
        challenger_origin_sha256=challenger_origin_sha256,
    )


def capacity_failures(bundle: ReportExportBundle, role: str) -> tuple[HbmCapacityFailure, ...]:
    memory = bundle.memory_ledger
    if isinstance(bundle, ExportBundle) and bundle.resident_memory_ledger is not None:
        rank_failures = tuple(HbmCapacityFailure(
            role, Slot.of(die.rank), die.stage, die.installed_hbm_bytes, die.usable_hbm_budget_bytes,
            die.total_used_bytes, die.load_peak_bytes,
        ) for die in bundle.resident_memory_ledger.dies if not die.fits_hbm)
        if rank_failures:
            return rank_failures
    return tuple(HbmCapacityFailure(
        role, EMPTY_SLOT, stage.stage, round(memory.die_hbm_capacity_bytes), round(stage.usable_hbm_budget_bytes),
        round(stage.total_hbm_bytes), round(stage.load_peak_hbm_bytes),
    ) for stage in memory.stage_budgets if not stage.fits_hbm
        or max(stage.total_hbm_bytes, stage.load_peak_hbm_bytes) > stage.usable_hbm_budget_bytes)


def seal_delivery(bundle: ExportBundle) -> ExportBundle:
    """Project generated-token delivery and HBM admission over the evaluated step."""
    if bundle.delivery is not None or not bundle.kpi_receipt.present:
        return bundle
    kpis = bundle.kpi_receipt.value
    role = bundle.representative_detail_ref.value.role if bundle.representative_detail_ref.present else {
        DEPLOYMENT_MODE_LABELS["pd_prefill"]: "pd_prefill",
        DEPLOYMENT_MODE_LABELS["pd_decode"]: "pd_decode",
    }.get(bundle.deployment_mode, "colocated")
    if role == "pd_prefill" and bundle.ttft_slo_ms.present and bundle.ttft_slo_ms.value == float_info.max:
        kpis = _without_sla(kpis)
        bundle = replace(bundle, ttft_slo_ms=EMPTY_SLOT)
    failures = capacity_failures(bundle, role)
    feasible = bundle.memory_ledger.fits_hbm and not failures
    prefill = bundle.phase == "prefill"
    input_tps = (kpis.goodput_cluster_tps.value if kpis.goodput_cluster_tps.status == "present" else None) if prefill else None
    goodput = kpis.goodput_cluster_tps
    window_scope = "evaluated_step"
    if prefill and goodput.status == "present" and bundle.tokens_per_seq > 0:
        # The evaluator counts processed prefill tokens. A completed prefill can commit
        # only the first generated token per sequence within this window.
        completes_prompt = bundle.context_tokens + bundle.tokens_per_seq >= bundle.prompt_tokens
        goodput = Metric.present(
            goodput.value / bundle.tokens_per_seq if completes_prompt and bundle.scope == "model" else 0.0
        )
        if completes_prompt and bundle.output_tokens == 1 and role == "colocated":
            window_scope = "one_token_completion"
    inapplicable_tpot = bundle.output_tokens == 1 and role not in {"decode", "pd_decode"}
    if not feasible:
        kpis = _gate_hbm_delivery(kpis)
        goodput = kpis.goodput_cluster_tps
        window_scope = "counterfactual_diagnostic"
    if inapplicable_tpot:
        kpis = replace(
            kpis, tpot_mean_ctx_ms=Metric.not_applicable(), tpot_tail_ctx_ms=Metric.not_applicable(),
            first_itl_ms=Metric.not_applicable(),
        )
    cluster = goodput.value if goodput.status == "present" else None
    per_die = kpis.goodput_tps_per_allocated_die.value if kpis.goodput_tps_per_allocated_die.status == "present" else None
    per_used = kpis.goodput_tps_per_used_die.value if kpis.goodput_tps_per_used_die.status == "present" else None
    if cluster is not None:
        per_die = cluster / kpis.allocated_dies if kpis.allocated_dies else None
        per_used = cluster / kpis.used_dies if kpis.used_dies else None
    original = kpis.goodput_cluster_tps.value if kpis.goodput_cluster_tps.status == "present" else None
    per_node = kpis.goodput_tps_per_node.value if kpis.goodput_tps_per_node.status == "present" else None
    if per_node is not None and original and cluster is not None:
        per_node *= cluster / original
    kpis = replace(
        kpis,
        goodput_cluster_tps=goodput,
        goodput_tps_per_allocated_die=Metric.present(per_die) if per_die is not None else kpis.goodput_tps_per_allocated_die,
        goodput_tps_per_used_die=Metric.present(per_used) if per_used is not None else kpis.goodput_tps_per_used_die,
        goodput_tps_per_node=Metric.present(per_node) if per_node is not None else kpis.goodput_tps_per_node,
    )
    input_rate = (scalar_present(input_tps) if input_tps is not None
                  else Metric.unobserved() if prefill else Metric.not_applicable())
    serving_rate = (scalar_present(per_die) if per_die is not None
                    else Metric.unobserved() if kpis.allocated_dies else Metric.not_applicable())
    passing_tps = kpis.passing_output_tps_per_allocated_die.value if kpis.passing_output_tps_per_allocated_die.status == "present" else None
    if passing_tps is not None:
        passing_rate = scalar_present(passing_tps)
    elif not feasible or kpis.sla_verdict in {"INAPPLICABLE", "UNCONSTRAINED"}:
        passing_rate = Metric.not_applicable()
    else:
        passing_rate = Metric.unobserved()
    return replace(
        bundle, kpi_receipt=Slot.of(kpis),
        throughput_tokens_per_s=cluster if cluster is not None else bundle.throughput_tokens_per_s,
        throughput_per_die_tokens_per_s=per_die if per_die is not None else bundle.throughput_per_die_tokens_per_s,
        delivery=ServingDeliveryReceipt(
            role, kpis.step_span_ns, window_scope, kpis.allocated_dies, kpis.used_dies, input_rate,
            serving_rate, passing_rate, feasible,
            kpis.sla_verdict if feasible else "INAPPLICABLE", failures,
        ),
    )


def _without_sla(kpis: StepKpiReceipt) -> StepKpiReceipt:
    return replace(
        kpis, passing_output_tps_per_allocated_die=Metric.unobserved(),
        sla_dimensions=(), sla_verdict="UNCONSTRAINED", tail_status="not_applicable",
        sla_metric=EMPTY_SLOT, sla_target_ms=EMPTY_SLOT, sla_margin_pct=Metric.unobserved(), sla_margin_ms=Metric.unobserved(), step_budget_ms=Metric.unobserved(),
    )


def _gate_hbm_delivery(kpis: StepKpiReceipt) -> StepKpiReceipt:
    return replace(
        _without_sla(kpis), goodput_cluster_tps=Metric.present(0.0), goodput_tps_per_allocated_die=Metric.present(0.0),
        goodput_tps_per_used_die=Metric.present(0.0), goodput_tps_per_node=Metric.present(0.0), decode_only_tps_per_decode_die=Metric.present(0.0), qps=Metric.present(0.0),
        b_sla_max=Metric.unobserved(), b_sla_certified_global=False, b_goodput_opt=Metric.unobserved(), first_wall_hit=Metric.present("hbm_capacity"),
    )


def seal_pd_delivery(selected: ExportBundle, prefill: ExportBundle, decode: ExportBundle) -> ExportBundle:
    p, d = prefill.delivery, decode.delivery
    delivery = selected.delivery
    assert p is not None and d is not None and delivery is not None and selected.kpi_receipt.present
    kpis = selected.kpi_receipt.value
    feasible = p.hbm_feasible and d.hbm_feasible
    allocated = p.allocated_dies + d.allocated_dies
    used = p.used_dies + d.used_dies
    if not feasible:
        kpis = _gate_hbm_delivery(kpis)
    cluster = kpis.goodput_cluster_tps.value if kpis.goodput_cluster_tps.status == "present" else None
    per_die = cluster / allocated if cluster is not None else None
    per_used = cluster / used if cluster is not None and used else None
    return replace(
        selected, deployment_mode=DEPLOYMENT_MODE_LABELS["pd_disaggregated"], deployment_total_dies=allocated,
        kpi_receipt=Slot.of(replace(kpis, allocated_dies=allocated, used_dies=used,
                            goodput_tps_per_allocated_die=Metric.present(per_die) if per_die is not None else Metric.unobserved(),
                            goodput_tps_per_used_die=Metric.present(per_used) if per_used is not None else Metric.unobserved(),
                            passing_output_tps_per_allocated_die=Metric.not_applicable())),
        throughput_tokens_per_s=cluster if cluster is not None else selected.throughput_tokens_per_s,
        throughput_per_die_tokens_per_s=per_die if per_die is not None else selected.throughput_per_die_tokens_per_s,
        delivery=replace(
            delivery, role="pd_disaggregated",
            service_window_scope=f"{selected.phase}_role_step" if feasible else "counterfactual_diagnostic",
            allocated_dies=allocated, used_dies=used,
            serving_output_tps_per_die=scalar_present(per_die) if per_die is not None else Metric.unobserved(),
            passing_output_tps_per_allocated_die=Metric.not_applicable(), hbm_feasible=feasible,
            sla_verdict=delivery.sla_verdict if feasible else "INAPPLICABLE",
            capacity_failures=p.capacity_failures + d.capacity_failures,
        ),
    )
